import { useEffect, useRef } from "react";

/**
 * Coherent, minimal car & cabin-monitoring animation.
 * Draws a sleek side-profile vehicle moving along a flowing road horizon with a sweeping
 * optical cabin-monitoring arc that periodically checks the driver focus point inside
 * the cabin and casts forward headlight beams—conveying real-time distraction detection
 * non-verbally in both pitch-black Dark Mode and neutral Light Mode.
 */
export function HeroCanvas() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const observer = new MutationObserver(() => {
      isDark = document.documentElement.getAttribute("data-theme") === "dark";
      if (reducedMotion) draw(0);
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    const pointer = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5 };
    let width = 0;
    let height = 0;
    let dpr = 1;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener("resize", resize);

    const onPointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      pointer.tx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      pointer.ty = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    };

    const onPointerLeave = () => {
      pointer.tx = 0.5;
      pointer.ty = 0.5;
    };

    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerleave", onPointerLeave);

    const drawWheel = (
      cx: number,
      cy: number,
      r: number,
      angle: number,
      strokeRgb: string,
      fillBg: string
    ) => {
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = fillBg;
      ctx.fill();
      ctx.strokeStyle = `rgba(${strokeRgb}, 0.85)`;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.52, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${strokeRgb}, 0.35)`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Subtle rotating spokes conveying smooth forward motion
      for (let i = 0; i < 5; i++) {
        const a = angle + (i * Math.PI * 2) / 5;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(a) * (r * 0.18), cy + Math.sin(a) * (r * 0.18));
        ctx.lineTo(cx + Math.cos(a) * (r * 0.48), cy + Math.sin(a) * (r * 0.48));
        ctx.strokeStyle = `rgba(${strokeRgb}, 0.42)`;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    };

    const draw = (t: number) => {
      ctx.clearRect(0, 0, width, height);

      pointer.x += (pointer.tx - pointer.x) * 0.05;
      pointer.y += (pointer.ty - pointer.y) * 0.05;

      const ink = isDark ? "245, 245, 245" : "17, 17, 17";
      const accent = isDark ? "138, 180, 248" : "26, 115, 232";
      const safe = isDark ? "52, 168, 83" : "24, 128, 56";
      const stageFill = isDark ? "#0a0a0a" : "#f7f7f7";

      const isCompact = width < 680;
      const roadY = height * (isCompact ? 0.68 : 0.72);
      const speed = t * 0.16;

      // 1. Ambient atmospheric streamlines (airflow above road)
      for (let i = 0; i < 5; i++) {
        const yBase = roadY - 46 - i * 32;
        ctx.beginPath();
        const steps = 48;
        for (let s = 0; s <= steps; s++) {
          const x = (s / steps) * width;
          const u = s / steps;
          const y =
            yBase +
            Math.sin(u * Math.PI * 2 + t * 0.0008 + i * 0.9) * (6 + i * 1.5);
          if (s === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.04 + i * 0.008 : 0.04 + i * 0.008})`;
        ctx.lineWidth = 0.9;
        ctx.stroke();
      }

      // 2. Road horizon & moving lane markers
      ctx.beginPath();
      ctx.moveTo(0, roadY);
      ctx.lineTo(width, roadY);
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.22 : 0.18})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      const dashLen = 44;
      const dashGap = 54;
      const stride = dashLen + dashGap;
      const dashOffset = speed % stride;
      ctx.beginPath();
      for (let x = -dashOffset; x < width + stride; x += stride) {
        ctx.moveTo(x, roadY + 18);
        ctx.lineTo(x + dashLen, roadY + 18);
      }
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.18 : 0.15})`;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Secondary lower perspective tick line
      const tickStride = 72;
      const tickOffset = (speed * 1.35) % tickStride;
      ctx.beginPath();
      for (let x = -tickOffset; x < width + tickStride; x += tickStride) {
        ctx.moveTo(x, roadY + 34);
        ctx.lineTo(x + 16, roadY + 34);
      }
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.08 : 0.08})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // 3. Position & scale the sleek side-profile car
      const scale = isCompact
        ? Math.min(0.72, width / 500)
        : Math.min(1.08, width / 960);
      const carCenterX = width * (isCompact ? 0.5 : 0.34) + (pointer.x - 0.5) * 14;
      const suspensionBounce = reducedMotion ? 0 : Math.sin(t * 0.0042) * 1.3;
      const wheelR = 23 * scale;
      const carBaseY = roadY - wheelR * 0.12 + suspensionBounce;

      ctx.save();
      ctx.translate(carCenterX, carBaseY);
      ctx.scale(scale, scale);

      // Forward headlight & road-sense beam cone
      const beamLen = 290;
      const beamGrad = ctx.createLinearGradient(142, -32, 142 + beamLen, -32);
      beamGrad.addColorStop(0, `rgba(${accent}, ${isDark ? 0.22 : 0.15})`);
      beamGrad.addColorStop(0.55, `rgba(${accent}, ${isDark ? 0.06 : 0.04})`);
      beamGrad.addColorStop(1, `rgba(${accent}, 0)`);

      ctx.beginPath();
      ctx.moveTo(146, -40);
      ctx.lineTo(146 + beamLen, -92);
      ctx.lineTo(146 + beamLen, 8);
      ctx.lineTo(146, -24);
      ctx.closePath();
      ctx.fillStyle = beamGrad;
      ctx.fill();

      // Subtle forward radar pulse wave traveling down the beam
      const pulsePhase = (t * 0.00055) % 1;
      const pulseDist = 34 + pulsePhase * 220;
      const pulseAlpha = (1 - pulsePhase) * (isDark ? 0.42 : 0.32);
      ctx.beginPath();
      ctx.arc(146, -32, pulseDist, -0.22, 0.16);
      ctx.strokeStyle = `rgba(${accent}, ${pulseAlpha})`;
      ctx.lineWidth = 1.25;
      ctx.stroke();

      // Ground shadow under car
      ctx.beginPath();
      ctx.ellipse(0, 4, 152, 6, 0, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${ink}, ${isDark ? 0.08 : 0.07})`;
      ctx.fill();

      // Car body silhouette (modern fastback sedan)
      ctx.beginPath();
      ctx.moveTo(-144, -22);
      ctx.lineTo(-142, -46);
      ctx.quadraticCurveTo(-136, -58, -110, -64);
      ctx.lineTo(-68, -72);
      ctx.bezierCurveTo(-36, -106, 22, -108, 66, -70);
      ctx.lineTo(126, -56);
      ctx.quadraticCurveTo(150, -50, 152, -32);
      ctx.lineTo(150, -16);
      ctx.quadraticCurveTo(148, -10, 134, -10);
      ctx.lineTo(-132, -10);
      ctx.quadraticCurveTo(-145, -10, -144, -22);
      ctx.closePath();

      ctx.fillStyle = stageFill;
      ctx.fill();
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.88 : 0.85})`;
      ctx.lineWidth = 1.65;
      ctx.stroke();

      // Cabin greenhouse glass outline
      ctx.beginPath();
      ctx.moveTo(-60, -68);
      ctx.bezierCurveTo(-32, -98, 20, -99, 56, -66);
      ctx.lineTo(-60, -66);
      ctx.closePath();
      ctx.fillStyle = `rgba(${accent}, ${isDark ? 0.07 : 0.06})`;
      ctx.fill();
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.45 : 0.4})`;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Subtle B-pillar line
      ctx.beginPath();
      ctx.moveTo(-2, -95);
      ctx.lineTo(-8, -66);
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.28 : 0.25})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Minimal shoulder character line
      ctx.beginPath();
      ctx.moveTo(-132, -46);
      ctx.quadraticCurveTo(10, -52, 136, -42);
      ctx.strokeStyle = `rgba(${ink}, ${isDark ? 0.16 : 0.15})`;
      ctx.lineWidth = 0.9;
      ctx.stroke();

      // Headlight & taillight accents
      ctx.beginPath();
      ctx.moveTo(138, -42);
      ctx.lineTo(150, -39);
      ctx.strokeStyle = `rgba(${accent}, 0.95)`;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(-142, -44);
      ctx.lineTo(-134, -44);
      ctx.strokeStyle = `rgba(220, 68, 55, ${isDark ? 0.9 : 0.85})`;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Inside-cabin driver focus & optical sensor node
      const driverX = 18;
      const driverY = -78;
      const sensorX = 50;
      const sensorY = -67;
      const sweep = Math.sin(t * 0.0014);
      const scanAngle = -0.35 + sweep * 0.18;

      // Steering wheel hint
      ctx.beginPath();
      ctx.moveTo(39, -67);
      ctx.lineTo(31, -78);
      ctx.strokeStyle = `rgba(${ink}, 0.48)`;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Subtle driver head dot inside cabin
      ctx.beginPath();
      ctx.arc(driverX, driverY - 4, 4.2, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${ink}, 0.72)`;
      ctx.lineWidth = 1.15;
      ctx.stroke();

      // Dashboard camera optical cone scanning driver gaze
      ctx.beginPath();
      ctx.moveTo(sensorX, sensorY);
      ctx.lineTo(driverX - 10, driverY - 12 + sweep * 5);
      ctx.lineTo(driverX - 6, driverY + 8 + sweep * 5);
      ctx.closePath();
      ctx.fillStyle = `rgba(${accent}, ${isDark ? 0.22 : 0.18})`;
      ctx.fill();

      // Live gaze-lock vector from driver to road horizon
      ctx.beginPath();
      ctx.moveTo(driverX + 4, driverY - 4);
      ctx.quadraticCurveTo(85, -78 + scanAngle * 14, 154, -44 + sweep * 6);
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = `rgba(${safe}, ${isDark ? 0.6 : 0.55})`;
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.setLineDash([]);

      // Animated pulse ring around cabin sensor
      const ringPhase = (t * 0.0011) % 1;
      ctx.beginPath();
      ctx.arc(driverX, driverY - 4, 7 + ringPhase * 13, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${safe}, ${(1 - ringPhase) * (isDark ? 0.55 : 0.45)})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // Cabin sensor dot
      ctx.beginPath();
      ctx.arc(sensorX, sensorY, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${accent}, 1)`;
      ctx.fill();

      // Wheels
      const wheelAngle = reducedMotion ? 0 : speed * 0.04;
      drawWheel(-90, -10, 23, wheelAngle, ink, stageFill);
      drawWheel(90, -10, 23, wheelAngle, ink, stageFill);

      ctx.restore();
    };

    if (reducedMotion) {
      draw(0);
    } else {
      let rafId = 0;
      const start = performance.now();
      const loop = (now: number) => {
        draw(now - start);
        rafId = window.requestAnimationFrame(loop);
      };
      rafId = window.requestAnimationFrame(loop);

      return () => {
        window.cancelAnimationFrame(rafId);
        observer.disconnect();
        window.removeEventListener("resize", resize);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerleave", onPointerLeave);
      };
    }

    return () => {
      observer.disconnect();
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerleave", onPointerLeave);
    };
  }, []);

  return (
    <div className="hero-scene-wrap">
      <canvas ref={canvasRef} className="hero-canvas" aria-hidden="true" />
      <div className="hero-tagline-overlay">
        <span className="hero-tagline-kicker mono">VigilDrive</span>
        <p className="hero-tagline-text">Every glance accounted for.</p>
      </div>
    </div>
  );
}
