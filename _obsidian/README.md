# Writing in Obsidian, publishing with Jekyll

The note in the vault is the source. `_posts` holds a copy of it, and
`_plugins/obsidian.rb` turns Obsidian syntax into HTML when the site is built.

- **Publish note** copies the note and its images here, shows what will go
  public, then commits and pushes just those files.
- **Copy note to site folder** stops after the copy, for previewing.

A note needs `title` and `date`. `draft: true` blocks publishing.
`%%comments%%` are removed before the note reaches this public repository.
Edit posts in the vault, not here: the next publish overwrites `_posts`.

## Preview

    export PATH="/opt/homebrew/opt/ruby@3.3/bin:$PATH"
    bundle install
    bundle exec jekyll serve

## Install or update the plugin

    cp -R _obsidian/blog-publisher "<vault>/.obsidian/plugins/"

Then turn on Blog Publisher under Settings > Community plugins.
