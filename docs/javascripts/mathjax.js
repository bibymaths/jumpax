// MathJax 3 configuration for pymdownx.arithmatex (generic mode).
// Arithmatex wraps math in \( ... \) and \[ ... \] inside elements with the
// "arithmatex" class; MathJax is told to process only those elements.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    tags: "ams",
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
  chtml: {
    displayAlign: "center",
  },
};

// With instant navigation, pages are swapped without a full reload, so math
// has to be typeset again every time a new document is shown.
if (typeof document$ !== "undefined") {
  document$.subscribe(() => {
    const mj = window.MathJax;
    if (!mj || !mj.startup || typeof mj.typesetPromise !== "function") {
      return; // MathJax is still loading; it typesets the page on startup.
    }
    mj.startup.output.clearCache();
    mj.typesetClear();
    mj.texReset();
    mj.typesetPromise();
  });
}
