import fs from 'fs';
import path from 'path';
import http from 'http';
import { marked } from 'marked';
import matter from 'gray-matter';
import hljs from 'highlight.js';
import { layout, postList, postPage, escHtml } from './template.js';

// ===== Config =====
const config = {
  title: 'Vladimir\'s Personal Padded Cell',        // change this
  author: 'Vladimir Monakhov',
  description: 'Writing about software, tools, and ideas.',
  url: 'https://yourdomain.com', // change when deploying
};

// ===== Paths =====
const ROOT = path.join(import.meta.dirname, '..');
const POSTS_DIR = path.join(ROOT, 'posts');
const PUBLIC_DIR = path.join(ROOT, 'public');
const SRC_DIR = import.meta.dirname;
const STATIC_DIR = path.join(ROOT, 'static');

// ===== Marked setup =====
marked.use({
  renderer: {
    code({ text, lang }) {
      const language = lang && hljs.getLanguage(lang) ? lang : 'plaintext';
      const highlighted = hljs.highlight(text, { language }).value;
      return `<pre><code class="hljs language-${language}">${highlighted}</code></pre>\n`;
    },
  },
});

// ===== Post parsing =====
function getPosts() {
  if (!fs.existsSync(POSTS_DIR)) return [];

  return fs.readdirSync(POSTS_DIR)
    .filter(f => f.endsWith('.md'))
    .map(filename => {
      const raw = fs.readFileSync(path.join(POSTS_DIR, filename), 'utf8');
      const { data, content: body } = matter(raw);

      if (!data.title || !data.date) {
        console.warn(`  Skipping ${filename}: missing title or date.`);
        return null;
      }

      const slug = data.slug || path.basename(filename, '.md');
      return {
        slug,
        title: data.title,
        date: data.date,
        pinned: Boolean(data.pinned),
        description: data.description || '',
        content: marked.parse(body),
      };
    })
    .filter(Boolean)
    .sort((a, b) => {
      if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
      return new Date(b.date) - new Date(a.date);
    });
}

// ===== Font Awesome =====
function copyFA() {
  const src = path.join(ROOT, 'node_modules/@fortawesome/fontawesome-free');
  const dest = path.join(PUBLIC_DIR, 'fontawesome');
  fs.cpSync(path.join(src, 'css'), path.join(dest, 'css'), { recursive: true });
  fs.cpSync(path.join(src, 'webfonts'), path.join(dest, 'webfonts'), { recursive: true });
}

// ===== Build =====
function build() {
  const t = Date.now();
  console.log('Building...');

  const posts = getPosts();

  fs.mkdirSync(PUBLIC_DIR, { recursive: true });
  fs.mkdirSync(path.join(PUBLIC_DIR, 'posts'), { recursive: true });

  copyFA();

  // Static assets (copy everything from static/)
  if (fs.existsSync(STATIC_DIR)) {
    for (const file of fs.readdirSync(STATIC_DIR)) {
      fs.copyFileSync(path.join(STATIC_DIR, file), path.join(PUBLIC_DIR, file));
    }
  }

  // Index
  const indexContent = `<div class="blog-intro">
    <h1>${escHtml(config.title)}</h1>
    <p>${escHtml(config.description)}</p>
    <img src="/vladimir_padded_cell.png" alt="" class="intro-img">
  </div>
  ${postList(posts)}`;

  fs.writeFileSync(
    path.join(PUBLIC_DIR, 'index.html'),
    layout({ title: config.title, description: config.description, content: indexContent, config })
  );

  // Posts
  for (const post of posts) {
    const dir = path.join(PUBLIC_DIR, 'posts', post.slug);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(
      path.join(dir, 'index.html'),
      layout({
        title: `${post.title} — ${config.title}`,
        description: post.description,
        content: postPage(post),
        config,
        isPost: true,
      })
    );
  }

  console.log(`Done. ${posts.length} post(s) in ${Date.now() - t}ms.`);
}

// ===== Dev server =====
function startServer(port = 3000) {
  const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css',
    '.js': 'application/javascript',
'.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.gif': 'image/gif',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
  };

  const server = http.createServer((req, res) => {
    let urlPath = req.url.split('?')[0];
    if (urlPath.endsWith('/')) urlPath += 'index.html';

    const filePath = path.join(PUBLIC_DIR, urlPath);

    const send = (fp) => {
      try {
        const data = fs.readFileSync(fp);
        res.writeHead(200, { 'Content-Type': MIME[path.extname(fp).toLowerCase()] || 'text/plain' });
        res.end(data);
        return true;
      } catch {
        return false;
      }
    };

    if (!send(filePath) && !send(filePath.replace(/\/?$/, '/index.html'))) {
      res.writeHead(404, { 'Content-Type': 'text/html' });
      res.end('<h1>404 Not Found</h1>');
    }
  });

  server.listen(port, () => {
    console.log(`\n  Dev server: http://localhost:${port}\n`);
  });

  return server;
}

// ===== Main =====
build();

if (process.argv.includes('--watch')) {
  const { watch } = await import('chokidar');

  startServer();

  const watched = [POSTS_DIR, SRC_DIR, STATIC_DIR].filter(fs.existsSync);
  const watcher = watch(watched, { ignoreInitial: true });

  let debounce;
  watcher.on('all', (event, filePath) => {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      console.log(`\n  ${event}: ${path.relative(ROOT, filePath)}`);
      try { build(); } catch (err) { console.error('Build error:', err.message); }
    }, 80);
  });

  console.log('Watching for changes... (Ctrl+C to stop)');
}
