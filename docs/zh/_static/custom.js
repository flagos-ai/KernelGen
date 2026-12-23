// _static/custom.js
document.addEventListener('DOMContentLoaded', function() {
    // 直接替换按钮文本
    const repoTexts = document.querySelectorAll('.btn-source-repository-button .btn__text-container');
    const editTexts = document.querySelectorAll('.btn-source-edit-button .btn__text-container');
    
    repoTexts.forEach(el => el.textContent = '代码仓库');
    editTexts.forEach(el => el.textContent = '建议编辑');
    
    // 替换tooltip文本
    document.querySelectorAll('[data-bs-original-title="源码库"]')
        .forEach(el => el.setAttribute('data-bs-original-title', '源码仓库'));
    
    document.querySelectorAll('[data-bs-original-title="Suggest edit"]')
        .forEach(el => el.setAttribute('data-bs-original-title', '建议编辑'));
});


// _static/custom.js
document.addEventListener('DOMContentLoaded', function() {
    // 1. 替换 Repository 和 Suggest edit 按钮文本
    const repoTexts = document.querySelectorAll('.btn-source-repository-button .btn__text-container');
    const editTexts = document.querySelectorAll('.btn-source-edit-button .btn__text-container');
    
    repoTexts.forEach(el => el.textContent = '代码仓库');
    editTexts.forEach(el => el.textContent = '建议编辑');
    
    // 2. 替换 tooltip 文本
    document.querySelectorAll('[data-bs-original-title="源码库"]')
        .forEach(el => el.setAttribute('data-bs-original-title', '源码仓库'));
    
    document.querySelectorAll('[data-bs-original-title="Suggest edit"]')
        .forEach(el => el.setAttribute('data-bs-original-title', '建议编辑'));
    
    // 3. 汉化 Light/Dark 主题切换按钮
    const themeButtons = document.querySelectorAll('.theme-switch-button');
    
    themeButtons.forEach(button => {
        // 替换 tooltip 文本
        if (button.getAttribute('data-bs-original-title') === 'light/dark') {
            button.setAttribute('data-bs-original-title', '日间/黑夜');
        }
        
        // 替换 aria-label 属性
        if (button.getAttribute('aria-label') === 'light/dark') {
            button.setAttribute('aria-label', '日间/黑夜');
        }
        
        // 如果有 title 属性也替换
        if (button.getAttribute('title') === 'light/dark') {
            button.setAttribute('title', '日间/黑夜');
        }
    });
});

// Rewrite llms.txt banner URLs to match the current RTD version and language.
// READTHEDOCS_DATA is injected by RTD on every hosted page.
document.addEventListener('DOMContentLoaded', function () {
    const rtd = typeof READTHEDOCS_DATA !== "undefined" ? READTHEDOCS_DATA : null;
    if (rtd && rtd.version && rtd.language) {
        const base = "https://docs.flagos.io/projects/kernelgen";
        document.querySelectorAll(".flagos-llms-url").forEach((code) => {
            code.textContent = `${base}/${rtd.language}/${rtd.version}/llms.txt`;
        });
    }

    // Copy button handler
    document.querySelectorAll(".flagos-copy-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const code = btn.previousElementSibling;
            if (!code) return;
            navigator.clipboard.writeText(code.textContent.trim()).then(() => {
                const original = btn.textContent;
                btn.textContent = btn.closest(".flagos-banner-zh") ? "已复制" : "Copied";
                setTimeout(() => { btn.textContent = original; }, 1500);
            });
        });
    });
});

// Per-page Markdown buttons: sphinx-llm generates a .md file (replace mode)
// alongside every .html page.
document.addEventListener("DOMContentLoaded", function () {
    const article = document.querySelector("article.bd-article");
    const h1 = article && article.querySelector("h1");
    if (!h1) return;

    const mdUrl = window.location.pathname
        .replace(/\/$/, "")
        .replace(/\.html$/, "")
        + ".md";
    const isZh = document.documentElement.lang.startsWith("zh");

    const wrap = document.createElement("div");
    wrap.className = "flagos-md-actions";

    const copyBtn = document.createElement("button");
    copyBtn.className = "flagos-md-btn";
    copyBtn.innerHTML =
      '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">' +
      '<rect x="5" y="2" width="9" height="11" rx="1.5" stroke="currentColor" stroke-width="1.4"/>' +
      '<path d="M3 4H2.5A1.5 1.5 0 001 5.5v8A1.5 1.5 0 002.5 15h7A1.5 1.5 0 0011 13.5V13" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>' +
      '</svg>' +
      '<span>' + (isZh ? "复制给 LLM" : "Copy for LLM") + '</span>';
    copyBtn.addEventListener("click", () => {
        const label = copyBtn.querySelector("span");
        fetch(mdUrl)
            .then(r => r.text())
            .then(text => navigator.clipboard.writeText(text))
            .then(() => {
                label.textContent = isZh ? "已复制！" : "Copied!";
                setTimeout(() => { label.textContent = isZh ? "复制给 LLM" : "Copy for LLM"; }, 1500);
            })
            .catch(() => { label.textContent = isZh ? "失败" : "Failed"; });
    });

    const sep = document.createElement("span");
    sep.className = "flagos-md-sep";
    sep.textContent = "·";

    const viewBtn = document.createElement("a");
    viewBtn.href = mdUrl;
    viewBtn.target = "_blank";
    viewBtn.className = "flagos-md-btn";
    viewBtn.innerHTML =
      '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">' +
      '<path d="M4 1.5h5.586L13 4.914V14.5H4V1.5z" stroke="currentColor" stroke-width="1.4"/>' +
      '<path d="M9 1.5V5h3.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>' +
      '<path d="M6 8h4M6 10.5h4M6 5.5h2" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>' +
      '</svg>' +
      '<span>' + (isZh ? "查看 Markdown" : "View as Markdown") + '</span>';

    wrap.appendChild(copyBtn);
    wrap.appendChild(sep);
    wrap.appendChild(viewBtn);
    h1.insertAdjacentElement("afterend", wrap);
});