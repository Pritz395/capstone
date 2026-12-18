(() => {
  const tabs = [...document.querySelectorAll(".tab")];
  const panels = [...document.querySelectorAll(".panel")];

  function show(id) {
    tabs.forEach((t) => {
      const on = t.dataset.tab === id;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    panels.forEach((p) => {
      const on = p.id === id;
      p.classList.toggle("active", on);
      if (on) p.removeAttribute("hidden");
      else p.setAttribute("hidden", "");
    });
    history.replaceState(null, "", `#${id}`);
  }

  tabs.forEach((t) => t.addEventListener("click", () => show(t.dataset.tab)));

  const fromHash = location.hash.replace("#", "");
  if (fromHash && document.getElementById(fromHash)) show(fromHash);
})();
