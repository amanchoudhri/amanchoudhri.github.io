# frozen_string_literal: true

# Lets posts be written in plain Obsidian Markdown.
#
# Files in _posts are copies of vault notes. Everything Obsidian-specific is
# interpreted here, at build time, so notes never need reformatting.
# Math is swapped for placeholders before Markdown runs and rendered afterwards,
# so Markdown can't mangle it.

require "cgi"

module Obsidian
  # Private-use characters: invisible to Markdown and dropped from heading ids.
  MATH = ["\uE000", "\uE001"].freeze
  CODE = ["\uE002", "\uE003"].freeze
  DIGITS = ("\uE010".."\uE019").to_a.join

  FENCE = /^(?<lead>[ \t>]*)(?<tick>`{3,}|~{3,})[^\n]*\n.*?^[ \t>]*\k<tick>[`~]*[ \t]*$/m
  INLINE_CODE = /(?<!`)(?<n>`+)(?!`).+?(?<!`)\k<n>(?!`)/m
  DISPLAY = /(?<!\\)\$\$(?<display>.+?)(?<!\\)\$\$/m
  # Same rule as Obsidian: no space just inside the dollars, no digit after.
  INLINE = /(?<![\\$])\$(?![\s$])(?<inline>(?:\\.|[^$\\\n])+?)(?<!\s)\$(?!\d)/
  LITERALS = /(?<code>#{FENCE}|#{INLINE_CODE})|#{DISPLAY}|#{INLINE}/m

  EMBED = /!\[\[(?<name>[^\]|#\n]+)(?:#[^\]|\n]*)?(?:\|(?<opt>[^\]\n]*))?\]\]/
  MD_IMAGE = %r{!\[(?<opt>[^\]\n]*)\]\((?<name>(?!/|\w+:)[^)\n]+)\)}
  IMAGE = /#{EMBED}|#{MD_IMAGE}/
  WIKILINK = /(?<!!)\[\[(?<target>[^\]|#\n]*)(?:#(?<heading>[^\]|\n]*))?(?:\|(?<label>[^\]\n]*))?\]\]/
  FOOTNOTE = /\^\[(?<body>(?:[^\[\]]|\[\g<body>\])*)\]/
  CALLOUT = /^> ?\[!(?<type>[\w-]+)\][+-]? *(?<title>[^\n]*)\n?(?<body>(?:^>[^\n]*(?:\n|\z))*)/
  TABLE_RULE = /^[ \t>]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/

  # Must match assetName() in the Obsidian plugin.
  def self.asset_name(name)
    File.basename(name.strip).downcase.gsub(/[^a-z0-9.]+/, "-")
  end

  def self.asset_path(slug, name)
    "/assets/img/posts/#{slug}/#{asset_name(name)}"
  end

  class Note
    attr_reader :images

    # link: ->(note name) { url or nil }
    def initialize(slug, link: ->(_) {})
      @slug = slug
      @link = link
      @math = []
      @code = []
      @images = []
    end

    def to_markdown(source)
      text = source.gsub(LITERALS) do
        m = Regexp.last_match
        if m[:code] then hold(CODE, @code, m[0])
        elsif m[:display] then hold(MATH, @math, [unquote(m[:display]), true])
        else hold(MATH, @math, [m[:inline], false])
        end
      end
      text = callouts(text)
      text = images_to_html(text)
      text = wikilinks(text)
      text = text.gsub(/==(?=\S)([^\n]+?)(?<=\S)==/, '<mark>\1</mark>')
      text = footnotes(text)
      text = literal_pipes(text)
      release(text, CODE) { |i| @code[i] }
    end

    # Yields (tex, display) for each expression; the block returns its HTML.
    def render_math(html)
      release(html, MATH) { |i| yield(*@math[i]) }
    end

    private

    def hold(marks, store, value)
      store << value
      marks[0] + (store.size - 1).to_s.tr("0-9", DIGITS) + marks[1]
    end

    def release(text, marks)
      text.gsub(/#{marks[0]}([#{DIGITS}]+)#{marks[1]}/) { yield Regexp.last_match(1).tr(DIGITS, "0-9").to_i }
    end

    # Display math inside a blockquote carries a ">" on each line.
    def unquote(tex)
      lines = tex.split("\n", -1)
      return tex unless lines.size > 1 && lines.drop(1).all? { |l| l.match?(/^\s*>/) }

      lines.map { |l| l.sub(/^\s*> ?/, "") }.join("\n")
    end

    def callouts(text)
      text.gsub(CALLOUT) do
        m = Regexp.last_match
        title = m[:title].strip.empty? ? m[:type].capitalize : m[:title].strip
        body = callouts(m[:body].gsub(/^> ?/, ""))
        %(\n<div class="callout callout-#{m[:type].downcase}" markdown="1">\n**#{title}**\n\n#{body}\n</div>\n\n)
      end
    end

    def images_to_html(text)
      # An image alone on its line is its own block, as Obsidian shows it.
      text = text.gsub(/^(?<pad>[ \t]*)(?<img>#{IMAGE})[ \t]*$/) { "\n#{$~[:pad]}#{$~[:img]}\n" }
      text.gsub(IMAGE) do
        m = Regexp.last_match
        path = Obsidian.asset_path(@slug, CGI.unescape(m[:name].gsub("+", "%2B")))
        @images << path
        alt = m[:opt].to_s
        width = alt[/(?:\A|\|)(\d+)(?:x\d+)?\z/, 1].to_i
        alt = alt.sub(/(?:\A|\|)\d+(?:x\d+)?\z/, "")
        style = width.positive? ? %( style="width: #{width}px; max-width: 100%") : ""
        %(<img src="#{path}" alt="#{CGI.escapeHTML(alt)}"#{style}>)
      end
    end

    # Links to published posts work; links to private notes become plain text.
    def wikilinks(text)
      text.gsub(WIKILINK) do
        m = Regexp.last_match
        target = m[:target].strip
        heading = m[:heading]&.strip
        label = m[:label] || (target.empty? ? heading : target)
        url = target.empty? ? "" : @link.call(target)
        next label.to_s unless url

        anchor = heading ? "##{heading.downcase.gsub(/[^\p{Word}\- ]/, "").tr(" ", "-")}" : ""
        "[#{label}](#{url}#{anchor})"
      end
    end

    def footnotes(text)
      notes = []
      text = text.gsub(FOOTNOTE) do
        notes << Regexp.last_match[:body]
        "[^inline-#{notes.size}]"
      end
      return text if notes.empty?

      text + "\n\n" + notes.each_with_index.map { |n, i| "[^inline-#{i + 1}]: #{n}" }.join("\n\n") + "\n"
    end

    # kramdown turns any line containing "|" into a table; Obsidian needs a rule row.
    def literal_pipes(text)
      text.split(/(\n[ \t]*\n)/).map do |block|
        table = block.lines.any? { |l| l.include?("|") && l.match?(TABLE_RULE) }
        table ? block : block.gsub(/(?<!\\)\|/, "\\|")
      end.join
    end
  end

  # Broken posts stop a production build, so the live site keeps its last good version.
  def self.problem(doc, message)
    message = "#{doc.relative_path}: #{message}"
    raise Jekyll::Errors::FatalException, message if Jekyll.env == "production"

    Jekyll.logger.warn "Obsidian:", message
  end

  def self.prepare(doc)
    slug = Jekyll::Utils.slugify(doc.data["slug"])
    link = lambda do |name|
      wanted = Jekyll::Utils.slugify(File.basename(name))
      doc.site.posts.docs.find { |p| Jekyll::Utils.slugify(p.data["slug"]) == wanted }&.url
    end
    note = Note.new(slug, link: link)
    doc.content = note.to_markdown(doc.content)
    note.images.each do |path|
      problem(doc, "missing image #{path}") unless File.file?(File.join(doc.site.source, path))
    end
    doc.data["description"] ||= doc.data["subtitle"]
    doc.data["jektex"] = "false" # math is rendered below, not by jektex's own hooks
    @notes ||= {}
    @notes[doc.path] = note
  end

  def self.finish(doc)
    doc.content = @notes.fetch(doc.path).render_math(doc.content) do |tex, display|
      html = escape_method(display ? "\\[" : "\\(", tex, doc.relative_path) # from jektex
      problem(doc, "invalid math: #{tex.strip}") if html.include?("katex-error")
      html
    end
  end
end

if defined?(Jekyll::Hooks)
  Jekyll::Hooks.register(:posts, :pre_render, priority: :high) { |doc| Obsidian.prepare(doc) }
  Jekyll::Hooks.register(:posts, :post_convert) { |doc| Obsidian.finish(doc) }
end
