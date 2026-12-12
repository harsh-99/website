# Harsh Maheshwari · personal site

Built with [Astro](https://astro.build). Posts are plain Markdown files. Every push to `main` rebuilds the site and publishes it to GitHub Pages.

## Add a blog post

**From the GitHub website (no setup):**

1. Open `src/content/blog/` in the repository and choose **Add file → Create new file**.
2. Name it `my-post-title.md` (the name becomes the address: `/blog/my-post-title/`).
3. Paste this at the top, then write the post below it in Markdown:

   ```markdown
   ---
   title: "My post title"
   description: "One sentence that shows in the post list and in link previews."
   date: 2026-12-20
   tags: ["efficient ml"]
   draft: false
   ---
   ```

4. Choose **Commit changes**. The post is live in about a minute.

**From your computer:**

```bash
npm install                      # once
npm run new -- "My post title"   # makes the file with the header filled in
npm run dev                      # preview at http://localhost:4321 while you write
git add . && git commit -m "New post" && git push
```

Posts with `draft: true` show only on your computer, never on the live site. Images go in `public/images/` and are linked as `/images/name.png`. Math works with `$...$` and `$$...$$`.

## Edit your details

Name, bio, links, experience and papers all live in `src/site.config.ts`. Leave a link as `''` to hide it. Your photo is `public/harsh.jpg`.

## Put it live (first time)

The site lives at **harshm.me**. `astro.config.mjs` and `public/CNAME` are already set for it.

1. **Buy the domain.** Sign in to Cloudflare, open **Domain Registration → Register Domains**, and buy `harshm.me`.
2. **Make a repository.** On GitHub, create a new **public** repository named `website`. Don't name it `harsh-99.github.io`, because that is your existing site.
3. **Upload the code.** Unzip the site, then on the empty repository's page choose **uploading an existing file** and drag in everything inside the folder, including the hidden `.github` folder (on a Mac, press Cmd+Shift+. in Finder to show it). Or from a terminal:

   ```bash
   git init -b main && git add . && git commit -m "First version"
   git remote add origin https://github.com/harsh-99/website.git
   git push -u origin main
   ```

4. **Turn on Pages.** In the repository, open **Settings → Pages** and set **Source** to **GitHub Actions**. The site builds on every push to `main`; the **Actions** tab shows each run.
5. **Add the domain on GitHub.** Still in **Settings → Pages**, type `harshm.me` under **Custom domain** and save.
6. **Point the domain at GitHub.** In Cloudflare, open `harshm.me` → **DNS → Records** and add these, each with **Proxy status** set to **DNS only** (grey cloud):

   | Type | Name | Content |
   |---|---|---|
   | A | `@` | `185.199.108.153` |
   | A | `@` | `185.199.109.153` |
   | A | `@` | `185.199.110.153` |
   | A | `@` | `185.199.111.153` |
   | CNAME | `www` | `harsh-99.github.io` |

7. **Turn on HTTPS.** Once GitHub shows the DNS check passed, tick **Enforce HTTPS** in **Settings → Pages**. It can take up to a day before the box can be ticked.

Optional: on GitHub, **Settings (your profile) → Pages → Add a domain** verifies that `harshm.me` is yours, so no one else can point a GitHub site at it.

Later, you can set the homepage on your Google Scholar profile to `https://harshm.me`.
