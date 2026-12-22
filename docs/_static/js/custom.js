document.addEventListener("DOMContentLoaded", () => {
  // Rewrite llms.txt banner URLs to match the current RTD version and language.
  // READTHEDOCS_DATA is injected by RTD on every hosted page.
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
