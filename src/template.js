function formatDate(date) {
  return new Date(date).toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    timeZone: 'UTC',
  });
}

function layout({ title, description, content, config, isPost = false }) {
  const root = isPost ? '../../' : '/';
  return `<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${escHtml(title)}</title>
  ${description ? `<meta name="description" content="${escAttr(description)}">` : ''}
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Mono:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="${root}fontawesome/css/all.min.css">
  <link rel="stylesheet" href="${root}styles.css">
  <script>
    // Apply stored theme before first paint to avoid flash
    (function () {
      var t = localStorage.getItem('theme') || 'dark';
      document.documentElement.setAttribute('data-theme', t);
    })();
  </script>
</head>
<body>
  <nav>
    <a href="/" class="brand">${escHtml(config.title)}</a>
    <div class="nav-right">
      <a href="https://github.com/vladim0105" class="x-link" target="_blank" rel="noopener noreferrer" aria-label="GitHub"><i class="fa-brands fa-github"></i></a>
      <a href="https://x.com/vladim0105" class="x-link" target="_blank" rel="noopener noreferrer" aria-label="X (Twitter)"><i class="fa-brands fa-x-twitter"></i></a>
      <button class="theme-toggle" id="theme-toggle" aria-label="Toggle theme"></button>
    </div>
  </nav>
  <main>
    ${content}
  </main>
  <footer>
    <span>© ${new Date().getFullYear()} ${escHtml(config.author)}</span>
  </footer>
  <script>
    (function () {
      function applyTheme(t) {
        document.documentElement.setAttribute('data-theme', t);
        var btn = document.getElementById('theme-toggle');
        if (btn) btn.innerHTML = t === 'dark'
          ? '<i class="fa-solid fa-moon"></i>'
          : '<i class="fa-solid fa-sun"></i>';
      }

      applyTheme(document.documentElement.getAttribute('data-theme'));

      window.toggleTheme = function () {
        var current = document.documentElement.getAttribute('data-theme');
        var next = current === 'dark' ? 'light' : 'dark';
        localStorage.setItem('theme', next);
        applyTheme(next);
      };

      document.getElementById('theme-toggle').addEventListener('click', toggleTheme);
    })();
  </script>
</body>
</html>`;
}

function postList(posts) {
  if (posts.length === 0) {
    return '<p class="empty">No posts yet.</p>';
  }
  return `<ul class="post-list">
${posts.map(p => `    <li${p.pinned ? ' class="pinned"' : ''}>
      <time datetime="${new Date(p.date).toISOString()}">${formatDate(p.date)}</time>
      <div class="post-list-right">
        ${p.pinned ? '<i class="fa-solid fa-thumbtack pin-icon"></i>' : ''}<a href="/posts/${p.slug}/">${escHtml(p.title)}</a>
      </div>
    </li>`).join('\n')}
  </ul>`;
}

function postPage(post) {
  return `<article>
    <header class="post-header">
      <h1>${escHtml(post.title)}</h1>
      <div class="post-meta">
        <time datetime="${new Date(post.date).toISOString()}">${formatDate(post.date)}</time>
      </div>
    </header>
    <div class="post-content">
      ${post.content}
    </div>
  </article>
  <a href="/" class="back-link">← all posts</a>`;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function escAttr(str) {
  return String(str).replace(/"/g, '&quot;');
}

export { layout, postList, postPage, escHtml };
