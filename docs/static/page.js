(function () {
  "use strict";

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };
  var NS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, parent) {
    var el = document.createElementNS(NS, tag);
    for (var k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  }
  function play(v) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }
  // Visibility watchers: plain scroll and resize checks, so they also work where IntersectionObserver is unreliable.
  var watchers = [], ticking = false;
  function ratioInView(el) {
    var r = el.getBoundingClientRect(), vh = window.innerHeight || document.documentElement.clientHeight;
    if (r.height <= 0) return 0;
    var vis = Math.min(r.bottom, vh) - Math.max(r.top, 0);
    return vis <= 0 ? 0 : vis / Math.min(r.height, vh);
  }
  function check(w) {
    var v = ratioInView(w.el) >= w.th;
    if (v === w.state) return;
    w.state = v;
    if (w.once && v) watchers.splice(watchers.indexOf(w), 1);
    w.fn(v);
  }
  function checkAll() { ticking = false; watchers.slice().forEach(check); }
  function schedule() { if (!ticking) { ticking = true; setTimeout(checkAll, 30); } }
  window.addEventListener("scroll", schedule, { passive: true });
  window.addEventListener("resize", schedule);
  window.addEventListener("load", schedule);
  setInterval(schedule, 800);
  function onVisible(el, fn, threshold, once) {
    watchers.push({ el: el, fn: fn, th: threshold || 0.25, once: !!once, state: null });
    schedule();
  }
  function easeOut(t) { return 1 - Math.pow(1 - t, 3); }
  function easeInOut(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }

  /* ---------- Reveal on scroll, with count-up numbers ---------- */
  function countUp(el) {
    var to = parseFloat(el.dataset.count), from = parseFloat(el.dataset.from || "0");
    var dec = parseInt(el.dataset.decimals || "0", 10), pre = el.dataset.prefix || "", suf = el.dataset.suffix || "";
    var comma = el.dataset.comma === "1", t0 = null, dur = 1300;
    function fmt(v) {
      var s = v.toFixed(dec);
      if (comma) s = s.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
      return pre + s + suf;
    }
    function step(ts) {
      if (t0 === null) t0 = ts;
      var t = Math.min(1, (ts - t0) / dur);
      el.textContent = fmt(from + (to - from) * easeOut(t));
      if (t < 1) requestAnimationFrame(step); else el.textContent = fmt(to);
    }
    requestAnimationFrame(step);
  }
  var revealEls = $$("[data-reveal]");
  if (!reduceMotion) {
    revealEls.forEach(function (el) {
      onVisible(el, function (vis) {
        if (!vis) return;
        el.classList.add("in");
        $$("[data-count]", el).forEach(countUp);
      }, 0.12, true);
    });
  } else {
    revealEls.forEach(function (el) { el.classList.add("in"); });
  }

  /* ---------- Top navigation ---------- */
  var nav = $("[data-topnav]"), hero = $(".hero");
  if (nav && hero) {
    var links = $$(".topnav-links a", nav);
    var secs = links.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
    var navTick = false;
    function navUpdate() {
      navTick = false;
      nav.classList.toggle("show", hero.getBoundingClientRect().bottom < 0);
      var mid = (window.innerHeight || 800) * 0.45, cur = -1;
      secs.forEach(function (s, i) {
        if (!s) return;
        var r = s.getBoundingClientRect();
        if (r.top <= mid && r.bottom > mid) cur = i;
      });
      links.forEach(function (l, i) { l.classList.toggle("on", i === cur); });
    }
    window.addEventListener("scroll", function () { if (!navTick) { navTick = true; requestAnimationFrame(navUpdate); } }, { passive: true });
    navUpdate();
  }

  /* ---------- Teaser wall: ten clips that restart together ---------- */
  var wall = $("[data-wall]");
  if (wall) {
    var clips = $$("video", wall), visible = false, waiting = 0;
    clips.forEach(function (v) { v.loop = false; v.removeAttribute("autoplay"); });
    function restartAll() {
      clips.forEach(function (v) { v.currentTime = 0; });
      if (visible && !reduceMotion) clips.forEach(play);
    }
    clips.forEach(function (v) {
      v.addEventListener("ended", function () {
        waiting += 1;
        if (waiting >= clips.length) { waiting = 0; restartAll(); }
      });
    });
    // Safety net: if a clip stalls, restart everything after 6 s.
    setInterval(function () {
      if (!visible || reduceMotion) return;
      if (clips.some(function (v) { return v.ended; }) && clips.every(function (v) { return v.ended || v.paused; })) { waiting = 0; restartAll(); }
    }, 6000);
    onVisible(wall, function (vis) {
      visible = vis;
      if (reduceMotion) return;
      if (vis) { waiting = 0; restartAll(); } else clips.forEach(function (v) { v.pause(); });
    }, 0.2);
    if (reduceMotion) {
      $$(".tile", wall).forEach(function (t) {
        var v = $("video", t);
        t.addEventListener("click", function () { if (v.paused) play(v); else v.pause(); });
      });
    }
  }

  /* ---------- Orbit explainer ---------- */
  var orbit = $("[data-orbit]");
  if (orbit) {
    var cam = $("[data-orbit-cam]", orbit), arc = $("[data-orbit-arc]", orbit), deg = $("[data-orbit-deg]", orbit);
    var ticks = $$("[data-tick]", orbit), figs = $$("[data-at]", orbit);
    var L = arc.getTotalLength(), CX = 150, CY = 150, R = 104;
    arc.style.strokeDasharray = L;
    var PLAY = 5200, HOLD = 1600, PERIOD = PLAY + HOLD, raf = null, start = null;
    function draw(theta) {
      var r = theta * Math.PI / 180;
      cam.setAttribute("transform", "translate(" + (CX + R * Math.sin(r)).toFixed(2) + " " + (CY + R * Math.cos(r)).toFixed(2) + ") rotate(" + (-theta).toFixed(2) + ")");
      arc.style.strokeDashoffset = (L * (1 - theta / 180)).toFixed(2);
      deg.textContent = Math.round(theta) + "°";
      ticks.forEach(function (g) { g.classList.toggle("hit", theta >= parseFloat(g.dataset.tick) - 0.5); });
      figs.forEach(function (f) { f.classList.toggle("lit", theta >= parseFloat(f.dataset.at) - 0.5); });
    }
    function frame(ts) {
      if (start === null) start = ts;
      var t = (ts - start) % PERIOD;
      draw(t < PLAY ? 180 * easeInOut(t / PLAY) : 180);
      raf = requestAnimationFrame(frame);
    }
    if (reduceMotion) { draw(180); }
    else {
      draw(0);
      orbit.classList.add("running");
      onVisible(orbit, function (vis) {
        if (vis && raf === null) { start = null; raf = requestAnimationFrame(frame); }
        else if (!vis && raf !== null) { cancelAnimationFrame(raf); raf = null; }
      }, 0.2);
    }
  }

  /* ---------- Charts (the paper's Fig. 3 values) ---------- */
  var dataEl = document.getElementById("gap-data"), chartsCard = $("[data-charts]");
  if (dataEl && chartsCard) {
    var D = JSON.parse(dataEl.textContent), metric = "rvf";
    var modelSvg = $('[data-chart="model"]', chartsCard), angleSvg = $('[data-chart="angle"]', chartsCard), objSvg = $('[data-chart="objbg"]', chartsCard);

    function gridAndAxis(g, x0, x1, y0, k) {
      var grid = svg("g", { "class": "grid" }, g), axis = svg("g", { "class": "axis" }, g);
      [0, 25, 50, 75, 100].forEach(function (v) {
        var y = y0 - v * k;
        svg("line", { x1: x0, x2: x1, y1: y, y2: y }, grid);
        svg("text", { x: x0 - 8, y: y + 4, "text-anchor": "end" }, axis).textContent = v;
      });
    }

    // Grouped bars; bars are drawn at full scale and shrunk with scaleY, so switching metric animates.
    function barChart(el, groups, opts) {
      var W = opts.w, x0 = 40, x1 = W - 8, y0 = 208, k = 1.8, bw = opts.bw, inner = 4;
      gridAndAxis(el, x0, x1, y0, k);
      var n = groups.length, step = (x1 - x0) / n, items = [];
      groups.forEach(function (gr, i) {
        var cx = x0 + step * (i + 0.5) + (gr.extra || 0);
        [["fam", -bw / 2 - inner / 2], ["unf", bw / 2 + inner / 2]].forEach(function (p) {
          var x = cx + p[1] - bw / 2;
          var rect = svg("rect", { "class": "bar " + p[0], x: x, y: y0 - 100 * k, width: bw, height: 100 * k, rx: 3 }, el);
          var lab = svg("text", { "class": "val", x: x + bw / 2, y: y0 }, el);
          items.push({ rect: rect, lab: lab, group: i, side: p[0] });
        });
        var xl = svg("text", { "class": "xlab" + (gr.bold ? " bold" : ""), x: cx, y: y0 + 22, "text-anchor": "middle" }, el);
        xl.textContent = gr.label;
      });
      function set(values, decimals) {
        items.forEach(function (it) {
          var v = values[it.group][it.side];
          it.rect.style.transform = "scaleY(" + (v / 100).toFixed(4) + ")";
          it.lab.style.transform = "translateY(" + (-(v * k) - 7).toFixed(1) + "px)";
          it.lab.textContent = values[it.group][it.side + "_label"] || v.toFixed(decimals);
        });
      }
      return { set: set };
    }

    function lineChart(el) {
      var x0 = 40, x1 = 392, y0 = 200, k = 1.75, ang = [45, 90, 135, 180];
      gridAndAxis(el, x0, x1, y0, k);
      var X = function (a) { return x0 + 26 + (a - 45) / 135 * (x1 - x0 - 52); };
      ang.forEach(function (a) { svg("text", { "class": "xlab", x: X(a), y: y0 + 22, "text-anchor": "middle" }, el).textContent = a + "°"; });
      var lines = { fam: svg("polyline", { "class": "line fam" }, el), unf: svg("polyline", { "class": "line unf" }, el) };
      var dots = { fam: [], unf: [] }, gaps = [];
      ang.forEach(function (a) {
        dots.unf.push(svg("circle", { "class": "dot unf", r: 4.5, cx: X(a), cy: y0 }, el));
        dots.fam.push(svg("circle", { "class": "dot fam", r: 4.5, cx: X(a), cy: y0 }, el));
        gaps.push(svg("text", { "class": "gaplab", x: X(a), y: y0 - 8 }, el));
      });
      var cur = null, anim = null;
      function render(vals) {
        ["fam", "unf"].forEach(function (s) {
          var pts = vals.map(function (v, i) { return X(ang[i]).toFixed(1) + "," + (y0 - v[s] * k).toFixed(1); });
          lines[s].setAttribute("points", pts.join(" "));
          dots[s].forEach(function (d, i) { d.setAttribute("cy", (y0 - vals[i][s] * k).toFixed(1)); });
        });
      }
      function set(vals, animate) {
        vals.forEach(function (v, i) { gaps[i].textContent = v.gap || ("+" + (v.fam - v.unf).toFixed(1)); });
        if (!cur || !animate || reduceMotion) { cur = vals; render(vals); return; }
        var from = cur, t0 = null;
        if (anim) cancelAnimationFrame(anim);
        function step(ts) {
          if (t0 === null) t0 = ts;
          var t = Math.min(1, (ts - t0) / 650), e = easeOut(t);
          var mid = from.map(function (f, i) { return { fam: f.fam + (vals[i].fam - f.fam) * e, unf: f.unf + (vals[i].unf - f.unf) * e }; });
          render(mid);
          if (t < 1) anim = requestAnimationFrame(step); else { cur = vals; anim = null; }
        }
        anim = requestAnimationFrame(step);
      }
      function drawIn() {
        if (reduceMotion) return;
        ["fam", "unf"].forEach(function (s) {
          var l = lines[s], len = l.getTotalLength();
          l.style.transition = "none"; l.style.strokeDasharray = len; l.style.strokeDashoffset = len;
          l.getBoundingClientRect();
          l.style.transition = "stroke-dashoffset 1.1s cubic-bezier(0.22, 1, 0.36, 1)"; l.style.strokeDashoffset = 0;
        });
      }
      return { set: set, drawIn: drawIn };
    }

    var models = D.per_model.rvf.map(function (d) { return { label: d.model, bold: d.model === "Average", extra: d.model === "Average" ? 14 : 0 }; });
    var mChart = barChart(modelSvg, models, { w: 720, bw: 30 });
    var aChart = lineChart(angleSvg);
    var oChart = barChart(objSvg, [{ label: "Background" }, { label: "Object" }], { w: 400, bw: 46 });
    var shown = false;

    function apply(animate) {
      mChart.set(D.per_model[metric], 0);
      aChart.set(D.per_angle[metric].map(function (d) { return { fam: d.fam, unf: d.unf, gap: d.gap }; }), animate);
      $$("[data-metric-label]", chartsCard).forEach(function (s) { s.textContent = metric.toUpperCase(); });
    }
    function showCharts() {
      if (shown) return;
      shown = true;
      [modelSvg, angleSvg, objSvg].forEach(function (s) { s.classList.add("on"); });
      apply(false);
      oChart.set([D.object_background.background, D.object_background.object], 1);
      aChart.drawIn();
    }
    $$("[data-metric]", chartsCard).forEach(function (b) {
      b.addEventListener("click", function () {
        metric = b.dataset.metric;
        $$("[data-metric]", chartsCard).forEach(function (o) { o.setAttribute("aria-checked", o === b ? "true" : "false"); });
        if (shown) apply(true); else showCharts();
      });
    });
    // Before the charts scroll into view, the line chart already holds its shape (no flat lines if animations are off).
    aChart.set(D.per_angle.rvf.map(function (d) { return { fam: d.fam, unf: d.unf, gap: d.gap }; }), false);
    if (reduceMotion || !("IntersectionObserver" in window)) showCharts();
    else onVisible(chartsCard, function (vis) { if (vis) showCharts(); }, 0.25);
  }

  /* ---------- 3D guidance: before and after in each model (the paper's Table 3) ---------- */
  var gEl = document.getElementById("guide-data"), gCard = $("[data-guide-chart]");
  if (gEl && gCard) {
    var G = JSON.parse(gEl.textContent), gmetric = "rvf";
    var MINUS = "−";
    var fmt1 = function (v) { return (v < 0 ? MINUS : "") + Math.abs(v).toFixed(1); };
    function dumbbell(el, o) {
      var X0 = 150, X1 = 492, top = 30, step = 44;
      var X = function (v) { return X0 + (v - o.lo) / (o.hi - o.lo) * (X1 - X0); };
      var rows = G.models.map(function (m) { return { label: m.model, sub: o.sub ? m.n + " videos" : "", m: m }; });
      rows.push({ label: o.allLabel, sub: "", m: G.all, all: true });
      var bottom = top + (rows.length - 1) * step + 24;
      o.ticks.forEach(function (v) {
        svg("line", { x1: X(v), x2: X(v), y1: top - 18, y2: bottom, "class": v === 0 && o.zero ? "zero" : "gridv" }, el);
        svg("text", { x: X(v), y: bottom + 16, "text-anchor": "middle", "class": "axis-t" }, el).textContent = v < 0 ? MINUS + Math.abs(v) : String(v);
      });
      if (o.zero) svg("text", { x: X(0), y: bottom + 30, "text-anchor": "middle", "class": "zlab" }, el).textContent = "no gap";
      var items = rows.map(function (r, i) {
        var y = top + i * step;
        if (r.all) svg("rect", { x: 2, y: y - 19, width: 516, height: 38, rx: 10, "class": "rowband" }, el);
        svg("text", { x: 12, y: y + (r.sub ? -2 : 4.5), "class": "rowlab" + (r.all ? " all" : "") }, el).textContent = r.label;
        if (r.sub) svg("text", { x: 12, y: y + 13, "class": "rowsub" }, el).textContent = r.sub;
        return {
          r: r,
          link: svg("line", { "class": "link", y1: y, y2: y }, el),
          b: svg("circle", { "class": "d-before", r: 6.5, cy: y }, el),
          a: svg("circle", { "class": "d-after", r: 7.5, cy: y }, el),
          vb: svg("text", { "class": "v-before", y: y + 4.5 }, el),
          va: svg("text", { "class": "v-after", y: y + 4.5 }, el),
          cur: null
        };
      });
      function place(it, b, a, labels) {
        var xb = X(b), xa = X(a), right = labels[1] >= labels[0];
        it.link.setAttribute("x1", xb.toFixed(1)); it.link.setAttribute("x2", xa.toFixed(1));
        it.b.setAttribute("cx", xb.toFixed(1)); it.a.setAttribute("cx", xa.toFixed(1));
        it.vb.setAttribute("x", (right ? xb - 12 : xb + 12).toFixed(1)); it.vb.setAttribute("text-anchor", right ? "end" : "start");
        it.va.setAttribute("x", (right ? xa + 13 : xa - 13).toFixed(1)); it.va.setAttribute("text-anchor", right ? "start" : "end");
      }
      var anim = null;
      // mode: "grow" (the after dot slides out of the before dot), "move" (between metrics) or "jump" (no animation)
      function set(key, mode) {
        var targets = items.map(function (it) { return it.r.m[key]; });
        items.forEach(function (it, i) { it.vb.textContent = fmt1(targets[i][0]); it.va.textContent = fmt1(targets[i][1]); });
        var froms = items.map(function (it, i) {
          if (mode === "grow" || !it.cur) return [targets[i][0], targets[i][0]];
          return it.cur;
        });
        if (anim) cancelAnimationFrame(anim);
        if (mode === "jump" || reduceMotion) {
          items.forEach(function (it, i) { it.cur = targets[i]; place(it, targets[i][0], targets[i][1], targets[i]); });
          return;
        }
        var t0 = null;
        function step(ts) {
          if (t0 === null) t0 = ts;
          var t = Math.min(1, (ts - t0) / 900), e = easeOut(t);
          items.forEach(function (it, i) {
            var b = froms[i][0] + (targets[i][0] - froms[i][0]) * e, a = froms[i][1] + (targets[i][1] - froms[i][1]) * e;
            place(it, b, a, targets[i]);
            if (t === 1) it.cur = targets[i];
          });
          if (t < 1) anim = requestAnimationFrame(step); else anim = null;
        }
        anim = requestAnimationFrame(step);
      }
      return { set: set };
    }
    var flagged = dumbbell($('[data-gchart="flagged"]', gCard), { lo: 0, hi: 100, ticks: [0, 25, 50, 75, 100], sub: true, allLabel: "All 137 flagged" });
    var gapc = dumbbell($('[data-gchart="gap"]', gCard), { lo: -10, hi: 25, ticks: [-10, 0, 10, 20], zero: true, allLabel: "All five models" });
    var gShown = false;
    function gApply(mode) {
      flagged.set(gmetric, mode);
      gapc.set("gap_" + gmetric, mode);
      $$("[data-gmetric-label]", gCard).forEach(function (s) { s.textContent = gmetric.toUpperCase(); });
    }
    gApply("jump");
    function gShow() { if (gShown) return; gShown = true; gApply("grow"); }
    $$("[data-gmetric]", gCard).forEach(function (b) {
      b.addEventListener("click", function () {
        gmetric = b.dataset.gmetric;
        $$("[data-gmetric]", gCard).forEach(function (o) { o.setAttribute("aria-checked", o === b ? "true" : "false"); });
        gShown = true;
        gApply("move");
      });
    });
    if (reduceMotion) gShown = true;
    else onVisible(gCard, function (vis) { if (vis) gShow(); }, 0.3, true);
  }

  /* ---------- Before/after comparison ---------- */
  var cmp = $("[data-compare]");
  if (cmp) {
    var box = $("[data-compare-box]", cmp), range = $(".c-range", cmp);
    var vWithout = $(".c-without", cmp), vWith = $(".c-with", cmp);
    var objLabel = $("[data-compare-object]", cmp), noteLabel = $("[data-compare-note]", cmp);
    var tabs = $$('[role="tab"]', cmp), cmpVisible = false;
    [vWithout, vWith].forEach(function (v) { v.loop = false; v.removeAttribute("autoplay"); });
    function setPos(p) { box.style.setProperty("--pos", p + "%"); }
    range.addEventListener("input", function () { setPos(range.value); });
    function restart() {
      vWithout.currentTime = 0; vWith.currentTime = 0;
      if (cmpVisible && !reduceMotion) { play(vWithout); play(vWith); }
    }
    var ends = 0;
    [vWithout, vWith].forEach(function (v) {
      v.addEventListener("ended", function () { ends += 1; if (ends >= 2) { ends = 0; restart(); } });
    });
    function select(tab, start) {
      tabs.forEach(function (t) { var on = t === tab; t.setAttribute("aria-selected", on ? "true" : "false"); t.tabIndex = on ? 0 : -1; });
      var key = tab.dataset.key, base = "static/videos/guidance/" + key;
      if (vWithout.getAttribute("src") !== base + "_without.mp4") {
        vWithout.poster = base + "_without.jpg"; vWithout.src = base + "_without.mp4";
        vWith.poster = base + "_with.jpg"; vWith.src = base + "_with.mp4";
      }
      if (tab.dataset.aspect) box.style.aspectRatio = tab.dataset.aspect;
      objLabel.textContent = tab.dataset.object;
      noteLabel.textContent = tab.dataset.note || "";
      ends = 0;
      if (start) restart();
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () { select(tab, true); });
      tab.addEventListener("keydown", function (e) {
        var j = null;
        if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
        else if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
        if (j === null) return;
        e.preventDefault(); tabs[j].focus(); select(tabs[j], true);
      });
    });
    vWith.addEventListener("loadedmetadata", function () {
      if (vWith.videoWidth) box.style.aspectRatio = vWith.videoWidth + " / " + vWith.videoHeight;
    });
    select(tabs[0], false);
    onVisible(box, function (vis) {
      cmpVisible = vis;
      if (vis) restart(); else { vWithout.pause(); vWith.pause(); }
    }, 0.3);
    if (reduceMotion) box.addEventListener("dblclick", function () { if (vWith.paused) { play(vWithout); play(vWith); } else { vWithout.pause(); vWith.pause(); } });
  }

  /* ---------- The paper's figures in a lightbox ---------- */
  var dlg = $("[data-lightbox-dialog]");
  if (dlg && dlg.showModal) {
    var img = $("img", dlg);
    $$("[data-lightbox]").forEach(function (b) {
      b.addEventListener("click", function () { img.src = b.dataset.lightbox; img.alt = b.dataset.alt || ""; dlg.showModal(); });
    });
    $("[data-lightbox-close]", dlg).addEventListener("click", function () { dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
  } else {
    $$("[data-lightbox]").forEach(function (b) { b.addEventListener("click", function () { window.open(b.dataset.lightbox, "_blank"); }); });
  }

  /* ---------- Copy the BibTeX entry ---------- */
  var copy = $("[data-copy]"), bib = document.getElementById("bibtex");
  if (copy && bib) {
    copy.addEventListener("click", function () {
      function done(text) { copy.textContent = text; setTimeout(function () { copy.textContent = "Copy"; }, 1600); }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(bib.textContent).then(function () { done("Copied"); }, function () { done("Select and copy"); });
      } else done("Select and copy");
    });
  }
})();

// Background orbit dots: hold them still for readers who ask for less motion.
(function () {
  var rings = document.querySelector(".bg-fx svg");
  if (rings && rings.pauseAnimations && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) rings.pauseAnimations();
})();
