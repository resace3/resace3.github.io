const chapters = [...document.querySelectorAll(".chapter")];
const dots = [...document.querySelectorAll(".chapters a")];
const header = document.querySelector(".sticky-header");
const progress = document.querySelector(".progress span");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let active = -1;

function updateScroll() {
  const maxScroll = document.documentElement.scrollHeight - innerHeight;
  progress.style.transform = "scaleX(" + (maxScroll > 0 ? scrollY / maxScroll : 0) + ")";

  const marker = header.offsetHeight + (innerHeight - header.offsetHeight) / 2;
  const index = Math.max(0, chapters.findLastIndex(chapter => chapter.getBoundingClientRect().top <= marker));
  if (index === active) return;
  active = index;
  dots.forEach((dot, i) => {
    if (i === index) dot.setAttribute("aria-current", "step");
    else dot.removeAttribute("aria-current");
  });
}

if ("IntersectionObserver" in window && !reducedMotion.matches) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("is-visible");
      observer.unobserve(entry.target);
    }
  }, { rootMargin: "0px 0px -9% 0px", threshold: 0.12 });

  chapters.forEach((chapter, chapterIndex) => {
    chapter.querySelectorAll(".copy > *, .panel, figcaption").forEach((item, index) => {
      if (chapterIndex === 0 && index < 2) return;
      item.style.setProperty("--reveal-delay", Math.min(index * 95, 420) + "ms");
      item.classList.add("reveal");
      observer.observe(item);
    });
  });
}

function updateHeaderHeight() {
  document.documentElement.style.setProperty("--top", header.offsetHeight + "px");
  updateScroll();
}

if ("ResizeObserver" in window) new ResizeObserver(updateHeaderHeight).observe(header);
updateHeaderHeight();

addEventListener("scroll", updateScroll, { passive: true });
addEventListener("resize", updateHeaderHeight);
