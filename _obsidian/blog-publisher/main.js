// Plain JavaScript on purpose: no build step. Obsidian loads this file as is.
//
// The plugin only copies: the note goes to _posts and its images to assets.
// Turning Obsidian syntax into HTML is the site's job (_plugins/obsidian.rb).

const obsidian = require("obsidian");
const { execFile } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const DEFAULTS = { repo: "~/aman/amanchoudhri.github.io" };
const BRANCH = "main";
const CODE = /^[ \t>]*(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t>]*\1[`~]*[ \t]*$|(?<!`)(`+)(?!`)[\s\S]+?(?<!`)\2(?!`)/;

const slugify = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");

// Must match Obsidian.asset_name in _plugins/obsidian.rb.
const assetName = (name) => path.basename(name.trim()).toLowerCase().replace(/[^a-z0-9.]+/g, "-");

// The repository is public, so %%comments%% must not reach it. As in Obsidian,
// an unclosed comment runs to the end of the note.
function stripComments(text) {
	const pattern = new RegExp(`(${CODE.source})|^[ \\t]*%%[\\s\\S]*?(?:%%[ \\t]*\\n|$(?![\\s\\S]))|%%[\\s\\S]*?(?:%%|$(?![\\s\\S]))`, "gm");
	return text.replace(pattern, (match, code) => (code ? match : ""));
}

// Names of vault images the note shows, skipping site paths, URLs and code.
function imageNames(text) {
	const body = text.replace(new RegExp(CODE.source, "gm"), "");
	const names = [...body.matchAll(/!\[\[([^\]|#\n]+)/g)].map((m) => m[1].trim());
	for (const m of body.matchAll(/!\[[^\]\n]*\]\((?!\/|\w+:)([^)\n]+)\)/g)) names.push(decodeURIComponent(m[1].trim()));
	return [...new Set(names)];
}

class BlogPublisher extends obsidian.Plugin {
	async onload() {
		this.settings = Object.assign({}, DEFAULTS, await this.loadData());
		this.addSettingTab(new BlogSettings(this.app, this));
		this.addNoteCommand("copy", "Copy note to site folder", (file) => this.copy(file));
		this.addNoteCommand("publish", "Publish note", (file) => this.publish(file));
	}

	addNoteCommand(id, name, action) {
		this.addCommand({
			id,
			name,
			checkCallback: (checking) => {
				const file = this.app.workspace.getActiveFile();
				if (!file || file.extension !== "md") return false;
				if (!checking) this.run(() => action(file));
				return true;
			},
		});
	}

	async run(action) {
		if (this.busy) return void new obsidian.Notice("Blog: still working on the last request.");
		this.busy = true;
		try {
			new obsidian.Notice(`Blog: ${await action()}`, 8000);
		} catch (error) {
			console.error("Blog Publisher", error);
			new obsidian.Notice(`Blog: ${error.message}`, 15000);
		} finally {
			this.busy = false;
		}
	}

	get repo() {
		return this.settings.repo.trim().replace(/^~(?=\/|$)/, os.homedir());
	}

	git(...args) {
		// Apps opened from the Dock lack Homebrew's PATH, which Git's login helper may need.
		const env = { ...process.env, PATH: `${process.env.PATH}:/opt/homebrew/bin:/usr/local/bin`, GIT_TERMINAL_PROMPT: "0" };
		return new Promise((resolve, reject) => {
			execFile("git", args, { cwd: this.repo, env, timeout: 60000 }, (error, stdout, stderr) =>
				error ? reject(new Error(`git ${args[0]} failed. ${(stderr || error.message).trim()}`)) : resolve(stdout)
			);
		});
	}

	// Checks everything before writing anything.
	async prepare(file) {
		const root = this.repo;
		if (!fs.existsSync(path.join(root, "_plugins", "obsidian.rb"))) {
			throw new Error(`${root} isn't the site, or its current branch can't read Obsidian notes.`);
		}
		await this.app.workspace.getActiveViewOfType(obsidian.MarkdownView)?.save();
		const text = stripComments(await this.app.vault.read(file));
		const info = obsidian.getFrontMatterInfo(text);
		const meta = (info.exists && obsidian.parseYaml(info.frontmatter)) || {};

		if (!meta.title) throw new Error("add a title property first.");
		const date = String(meta.date ?? "").slice(0, 10);
		if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("add a date property (YYYY-MM-DD) first.");
		if (meta.draft === true) throw new Error("this note is marked as a draft.");
		const slug = slugify(file.basename);
		if (!slug) throw new Error("the note's name needs some letters or numbers for its URL.");

		const imageDir = path.join("assets", "img", "posts", slug);
		const images = new Map();
		for (const name of imageNames(text.slice(info.contentStart))) {
			const source = this.app.metadataCache.getFirstLinkpathDest(name, file.path);
			if (!source) throw new Error(`can't find the image "${name}".`);
			if (!/^(png|jpe?g|gif|svg|webp|avif)$/i.test(source.extension)) throw new Error(`"${name}" isn't an image, so it can't be embedded.`);
			const target = path.join(imageDir, assetName(name));
			if (images.has(target) && images.get(target) !== source) throw new Error(`two images would both be saved as ${path.basename(target)}. Rename one.`);
			images.set(target, source);
		}

		if (meta.thumbnail) {
			const name = path.basename(String(meta.thumbnail));
			const target = path.join("assets", "img", "thumbnails", name);
			const source = this.app.metadataCache.getFirstLinkpathDest(String(meta.thumbnail), file.path);
			if (source) images.set(target, source);
			else if (!fs.existsSync(path.join(root, target))) throw new Error(`can't find the thumbnail "${name}".`);
		}
		return { title: String(meta.title), text, slug, post: path.join("_posts", `${date}-${slug}.md`), imageDir, images };
	}

	async write({ text, slug, post, imageDir, images }) {
		const root = this.repo;
		const paths = [post, imageDir, ...images.keys()];
		// A changed date changes the file name; replace the old copy.
		for (const name of fs.readdirSync(path.join(root, "_posts"))) {
			const old = path.join("_posts", name);
			if (old !== post && name.replace(/^\d{4}-\d{2}-\d{2}-/, "") === `${slug}.md`) {
				fs.unlinkSync(path.join(root, old));
				paths.push(old);
			}
		}
		fs.writeFileSync(path.join(root, post), text);

		// This folder belongs to this post, so drop images it no longer uses.
		const folder = path.join(root, imageDir);
		for (const name of fs.existsSync(folder) ? fs.readdirSync(folder) : []) {
			if (!images.has(path.join(imageDir, name))) fs.unlinkSync(path.join(folder, name));
		}
		for (const [target, source] of images) {
			fs.mkdirSync(path.dirname(path.join(root, target)), { recursive: true });
			fs.writeFileSync(path.join(root, target), Buffer.from(await this.app.vault.readBinary(source)));
		}
		return paths;
	}

	async copy(file) {
		const post = await this.prepare(file);
		await this.write(post);
		return `copied to ${post.post}. Nothing is published yet.`;
	}

	async publish(file) {
		const branch = (await this.git("branch", "--show-current")).trim();
		if (branch !== BRANCH) throw new Error(`the site folder is on "${branch}". Switch it to ${BRANCH} to publish.`);
		await this.git("fetch", "origin", BRANCH);
		await this.git("merge", "--ff-only", `origin/${BRANCH}`);

		const post = await this.prepare(file);
		const paths = await this.write(post);
		const status = await this.git("status", "--porcelain", "-z", "-uall", "--no-renames", "--", ...paths);
		const changed = status.split("\0").filter(Boolean).map((line) => line.slice(3));
		const waiting = (await this.git("log", "--format=%s", `origin/${BRANCH}..HEAD`)).split("\n").filter(Boolean);
		if (!changed.length && !waiting.length) return "already up to date.";

		if (!(await new ConfirmPublish(this.app, post.title, changed, waiting).ask())) {
			return "not published. The copy is still in the site folder.";
		}
		if (changed.length) {
			await this.git("add", "-A", "--", ...changed);
			// Naming the paths keeps any other staged work out of the commit.
			await this.git("commit", "-m", `Publish: ${post.title}`, "--", ...changed);
		}
		await this.git("push", "origin", `HEAD:${BRANCH}`);
		return `published "${post.title}". The site updates in a few minutes.`;
	}
}

class ConfirmPublish extends obsidian.Modal {
	constructor(app, title, changed, waiting) {
		super(app);
		Object.assign(this, { title, changed, waiting, answer: false });
	}

	ask() {
		return new Promise((resolve) => {
			this.resolve = resolve;
			this.open();
		});
	}

	onOpen() {
		this.titleEl.setText(`Publish "${this.title}"?`);
		this.list("These files will go to your public site:", this.changed);
		this.list("These earlier commits haven't been pushed and will go too:", this.waiting);
		new obsidian.Setting(this.contentEl)
			.addButton((b) => b.setButtonText("Cancel").onClick(() => this.close()))
			.addButton((b) => b.setButtonText("Publish").setCta().onClick(() => { this.answer = true; this.close(); }));
	}

	list(heading, items) {
		if (!items.length) return;
		this.contentEl.createEl("p", { text: heading });
		const ul = this.contentEl.createEl("ul");
		for (const text of items) ul.createEl("li", { text });
	}

	onClose() {
		this.resolve(this.answer);
	}
}

class BlogSettings extends obsidian.PluginSettingTab {
	constructor(app, plugin) {
		super(app, plugin);
		this.plugin = plugin;
	}

	display() {
		this.containerEl.empty();
		new obsidian.Setting(this.containerEl)
			.setName("Site folder")
			.setDesc("The local Git repository for your site.")
			.addText((t) => t.setValue(this.plugin.settings.repo).onChange(async (value) => {
				this.plugin.settings.repo = value;
				await this.plugin.saveData(this.plugin.settings);
			}));
	}
}

module.exports = BlogPublisher;
Object.assign(module.exports, { slugify, assetName, stripComments, imageNames });
