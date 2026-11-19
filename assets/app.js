/* RAIZ — comportamento e efeitos do painel.
   Um efeito-assinatura (a nuvem de casos girando devagar) + movimentos que respondem às ações:
   números que rolam até o novo valor, manchete que pisca quando muda, menu que acompanha a rolagem.
   Tudo desligado quando o sistema pede menos movimento (prefers-reduced-motion). */
(function () {
  "use strict";
  var reduzir = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function quandoExistir(sel, cb, tentativas) {
    var el = document.querySelector(sel);
    if (el) return cb(el);
    if ((tentativas || 0) > 200) return;
    setTimeout(function () { quandoExistir(sel, cb, (tentativas || 0) + 1); }, 300);
  }

  /* ---------------- guia de primeira visita ---------------- */
  function guia(abrir) {
    var t = document.getElementById("tour");
    if (!t) return;
    t.classList.toggle("aberto", abrir);
    if (abrir) { var b = document.getElementById("btn-tour-ok"); if (b) setTimeout(function () { b.focus(); }, 50); }
    else { try { localStorage.setItem("raiz_guia_visto", "1"); } catch (e) {} }
  }
  quandoExistir("#tour", function () {
    var visto = null;
    try { visto = localStorage.getItem("raiz_guia_visto"); } catch (e) {}
    if (!visto) guia(true);
  });

  document.addEventListener("click", function (e) {
    var botao = e.target.closest ? e.target.closest("button") : null;
    var id = botao ? botao.id : "";
    if (id === "btn-ajuda") guia(true);
    if (id === "btn-tour-ok") guia(false);
    if (e.target.id === "tour") guia(false);
    if (e.target.id === "modal-envio") { var f = document.getElementById("btn-fechar-envio"); if (f) f.click(); }
  });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    var t = document.getElementById("tour");
    if (t && t.classList.contains("aberto")) return guia(false);
    var m = document.getElementById("modal-envio");
    if (m && m.classList.contains("aberto")) { var f = document.getElementById("btn-fechar-envio"); if (f) f.click(); }
  });

  /* ---------------- menu acompanha a rolagem ---------------- */
  quandoExistir("#sim", function () {
    if (!("IntersectionObserver" in window)) return;
    var abas = Array.prototype.slice.call(document.querySelectorAll(".tabs .tab"));
    var obs = new IntersectionObserver(function (entradas) {
      entradas.forEach(function (en) {
        if (!en.isIntersecting) return;
        abas.forEach(function (a) { a.classList.toggle("ativo", a.getAttribute("href") === "#" + en.target.id); });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    ["painel", "territorios", "analises", "sim", "recomendacao"].forEach(function (id) {
      var el = document.getElementById(id); if (el) obs.observe(el);
    });
  });

  /* ---------------- efeito-assinatura: nuvem de casos girando ---------------- */
  var pausado = false, retomar = null, angulo = null, ultimoRelayout = 0;
  function girar(ts) {
    var gd = document.querySelector("#g-nuvem .js-plotly-plot");
    if (gd && !pausado && !document.hidden && gd._fullLayout && gd._fullLayout.scene && window.Plotly) {
      var cena = gd._fullLayout.scene, sc = cena._scene;
      var cam = (sc && sc.getCamera) ? sc.getCamera() : (cena.camera || {});
      var eye = cam.eye || { x: 1.5, y: 0.9, z: 0.5 }, c = cam.center || { x: 0, y: 0, z: 0 }, up = cam.up || { x: 0, y: 0, z: 1 };
      var r = Math.sqrt(Math.pow(eye.x - c.x, 2) + Math.pow(eye.y - c.y, 2)) || 1.75;
      if (angulo === null) angulo = Math.atan2(eye.y - c.y, eye.x - c.x);
      angulo += 0.0025;
      var nx = c.x + r * Math.cos(angulo), ny = c.y + r * Math.sin(angulo);
      try {
        if (sc && sc.camera && sc.camera.lookAt) {          // câmera do motor 3D: gira sem re-renderizar o gráfico
          sc.camera.lookAt([nx, ny, eye.z], [c.x, c.y, c.z], [up.x, up.y, up.z]);
          if (sc.glplot && sc.glplot.redraw) sc.glplot.redraw();
        } else if (ts - ultimoRelayout > 80) {               // reserva: API pública (mais pesada)
          ultimoRelayout = ts;
          window.Plotly.relayout(gd, { "scene.camera.eye": { x: nx, y: ny, z: eye.z } });
        }
      } catch (e) { /* sem WebGL ou API mudou: a nuvem só fica parada */ }
    }
    requestAnimationFrame(girar);
  }
  if (!reduzir) {
    // pausa enquanto o ponteiro está sobre a nuvem (delegação: sobrevive a re-renderizações do Dash)
    document.addEventListener("pointerover", function (e) {
      if (e.target.closest && e.target.closest("#g-nuvem")) { pausado = true; clearTimeout(retomar); }
    });
    document.addEventListener("pointerout", function (e) {
      var de = e.target.closest && e.target.closest("#g-nuvem");
      var para = e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest("#g-nuvem");
      if (de && !para) retomar = setTimeout(function () { pausado = false; angulo = null; }, 1500);
    });
    quandoExistir("#g-nuvem", function () { requestAnimationFrame(girar); });
  }

  /* ---------------- números rolam até o novo valor ---------------- */
  var SEL_NUM = ".big, .passo b, .stats3 b, .gauge-anel b, #hero-n";
  var RE_NUM = /-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:,\d+)?/;
  var estado = new WeakMap();

  function lerNumero(txt) {
    var m = (txt || "").match(RE_NUM);
    if (!m) return null;
    var bruto = m[0], dec = (bruto.split(",")[1] || "").length;
    return { valor: parseFloat(bruto.replace(/\./g, "").replace(",", ".")), dec: dec, ini: m.index, fim: m.index + bruto.length };
  }
  function fmt(v, dec) {
    return v.toLocaleString("pt-BR", { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }
  function animar(el, textoNo, antigo, final) {
    var n0 = lerNumero(antigo), n1 = lerNumero(final);
    if (!n0 || !n1 || n0.valor === n1.valor || reduzir) return;
    var pre = final.slice(0, n1.ini), pos = final.slice(n1.fim), t0 = null, dur = 650;
    var st = { escrito: null, final: final };
    estado.set(el, st);
    function passo(ts) {
      if (estado.get(el) !== st) return;              // outra animação assumiu
      if (textoNo.nodeValue !== st.escrito && st.escrito !== null) { estado.delete(el); return; } // React mudou
      if (t0 === null) t0 = ts;
      var k = Math.min(1, (ts - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      var txt = k < 1 ? pre + fmt(n0.valor + (n1.valor - n0.valor) * e, n1.dec) + pos : final;
      st.escrito = txt; textoNo.nodeValue = txt;
      if (k < 1) requestAnimationFrame(passo); else setTimeout(function () { if (estado.get(el) === st) estado.delete(el); }, 0);
    }
    requestAnimationFrame(passo);
  }

  var ultimo = new WeakMap();
  function observar() {
    var mo = new MutationObserver(function (lista) {
      lista.forEach(function (m) {
        var no = m.type === "characterData" ? m.target : (m.addedNodes[0] && m.addedNodes[0].nodeType === 3 ? m.addedNodes[0] : null);
        var el = no ? no.parentElement : (m.target.nodeType === 1 ? m.target : null);
        if (!el) return;
        /* manchete mudou -> pisca uma vez */
        var manch = el.closest && el.closest(".manchete");
        if (manch && !reduzir) {
          var antes = ultimo.get(manch), agora = manch.textContent;
          if (antes && antes !== agora) {
            manch.classList.remove("mudou"); void manch.offsetWidth; manch.classList.add("mudou");
          }
          ultimo.set(manch, agora);
        }
        /* números */
        if (!no || !el.matches || !el.matches(SEL_NUM)) return;
        var st = estado.get(el);
        if (st && no.nodeValue === st.escrito) return;  // mudança feita pela própria animação
        var novo = no.nodeValue, anterior = ultimo.get(el);
        ultimo.set(el, novo);
        if (anterior && anterior !== novo) animar(el, no, st ? st.escrito || anterior : anterior, novo);
      });
    });
    mo.observe(document.body, { subtree: true, childList: true, characterData: true });
  }
  quandoExistir(".principal", observar);

  /* ---------------- dropdowns em português ---------------- */
  new MutationObserver(function () {
    document.querySelectorAll("input.dash-dropdown-search").forEach(function (i) {
      if (i.placeholder !== "Buscar…") i.placeholder = "Buscar…";
    });
  }).observe(document.body, { subtree: true, childList: true });
})();
