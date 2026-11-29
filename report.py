"""Plain-language report on one run of the algorithm (no Streamlit needed)."""
import numpy as np


def _level_psnr(p, ar):
    if not np.isfinite(p) or p >= 40:
        return ("very close to the original", "قريبة جدًا من الأصل")
    if p >= 30:
        return ("close to the original", "قريبة من الأصل")
    if p >= 20:
        return ("visibly different from the original", "تختلف عن الأصل بوضوح")
    return ("far from the original", "بعيدة عن الأصل")


def build(A, It, valid, ok, q, kind, params, interp, r, lang="English"):
    """A: original, It: reconstruction, valid: comparable mask, ok: source in domain,
    q: dict of measures (rho, MSEc, PSNRc, SSIMc, MSE, PSNR, SSIM)."""
    N, M = A.shape
    ar = lang != "English"
    d = np.abs(A.astype(float) - It)[valid] if valid.any() else np.array([0.0])
    gy, gx = np.gradient(A.astype(float))
    edge = np.hypot(gx, gy) >= np.percentile(np.hypot(gx, gy), 90)
    de = np.abs(A.astype(float) - It)[valid & edge]
    dn = np.abs(A.astype(float) - It)[valid & ~edge]
    mean_edge = float(de.mean()) if de.size else float("nan")
    mean_flat = float(dn.mean()) if dn.size else float("nan")
    lvl = _level_psnr(q["PSNRc"], ar)[1 if ar else 0]
    interp_txt = {"bilinear": ("bilinear", "الخطي (bilinear)"), "nearest": ("nearest neighbour", "الأقرب (nearest neighbour)")}[interp][1 if ar else 0]
    L = []
    if not ar:
        L.append("## Report")
        L.append(f"**Image:** {M} × {N} pixels (M columns, N rows), grayscale. **Embedding radius** r = {r:.2f}. **Interpolation:** {interp_txt}.")
        if kind == "mobius":
            a, th = params["a"], params["theta_deg"]
            L.append(f"**Function:** Möbius map g with a = {a.real:+.2f}{a.imag:+.2f}i and θ = {th}°. It maps the unit disc onto itself and moves the point a to the centre. "
                     f"At a the image is magnified by 1/(1−|a|²) = {1/(1-abs(a)**2):.2f}, and it is compressed on the opposite side.")
        else:
            L.append(f"**Function:** f(z) = z + εz² with ε = {params['eps']:.2f}. It is univalent in the unit disc but does not map it onto itself, "
                     f"so {100*(1-ok.mean()):.2f}% of the pixels of the disc have no source in the image and are filled with the background value.")
        L.append(f"**What was compared.** The image was transformed (I′) and then rebuilt with the inverse (Ĩ). Only {q['rho']:.1f}% of the pixels can be compared, "
                 f"because the rest of Ĩ would need pixels that lie outside the original image.")
        L.append(f"**Result on the comparable pixels.** MSE = {q['MSEc']:.2f}, PSNR = {q['PSNRc']:.1f} dB, SSIM = {q['SSIMc']:.3f}. "
                 f"As a rough guide, the rebuilt image is {lvl}. The mean absolute difference is {d.mean():.2f} grey levels, the largest is {d.max():.0f}, "
                 f"and {100*np.mean(d>10):.1f}% of the comparable pixels differ by more than 10 levels.")
        if np.isfinite(mean_edge) and np.isfinite(mean_flat):
            L.append(f"**Where the differences are.** On the strongest edges (top 10% of the gradient) the mean difference is {mean_edge:.2f}, on the other pixels {mean_flat:.2f}. "
                     f"Interpolation averages neighbouring pixels, so it blurs edges more than flat regions.")
        L.append(f"**Whole image.** MSE = {q['MSE']:.2f}, PSNR = {q['PSNR']:.2f} dB, SSIM = {q['SSIM']:.3f}. These are lower because the pixels that cannot be rebuilt count as errors.")
        L.append("*Educational tool for the thesis experiments; it is not a medical device and makes no diagnostic claim.*")
    else:
        L.append("## تقرير")
        L.append(f"**الصورة:** {M} × {N} بكسل (M أعمدة، N صفوف)، بتدرج رمادي. **نصف قطر التضمين** r = {r:.2f}. **الاستيفاء:** {interp_txt}.")
        if kind == "mobius":
            a, th = params["a"], params["theta_deg"]
            L.append(f"**الدالة:** تحويل موبيوس g بـ a = {a.real:+.2f}{a.imag:+.2f}i وθ = {th}°. يحوّل القرص الوحدة إلى نفسه وينقل النقطة a إلى المركز. "
                     f"عند a تُكبَّر الصورة بمعامل 1/(1−|a|²) = {1/(1-abs(a)**2):.2f}، وتنضغط في الجهة المقابلة.")
        else:
            L.append(f"**الدالة:** f(z) = z + εz² بـ ε = {params['eps']:.2f}. هي أحادية في القرص الوحدة لكنها لا تحوّله إلى نفسه، "
                     f"فيوجد {100*(1-ok.mean()):.2f}% من بكسلات القرص بلا مصدر في الصورة، وتُملأ بقيمة الخلفية.")
        L.append(f"**ما الذي قورن؟** حُوّلت الصورة (I′) ثم أُعيد بناؤها بالتحويل العكسي (Ĩ). لا يمكن مقارنة إلا {q['rho']:.1f}% من البكسلات، "
                 f"لأن الباقي يحتاج إلى بكسلات تقع خارج الصورة الأصلية.")
        L.append(f"**النتيجة على البكسلات القابلة للمقارنة.** MSE = {q['MSEc']:.2f} وPSNR = {q['PSNRc']:.1f} dB وSSIM = {q['SSIMc']:.3f}. "
                 f"وعلى سبيل التقريب، الصورة المعادة {lvl}. متوسط الفرق المطلق {d.mean():.2f} درجة رمادية، وأكبر فرق {d.max():.0f}، "
                 f"و{100*np.mean(d>10):.1f}% من البكسلات القابلة للمقارنة يزيد فرقها عن 10 درجات.")
        if np.isfinite(mean_edge) and np.isfinite(mean_flat):
            L.append(f"**أين الفروق؟** على أقوى الحواف (أعلى 10% في التدرج) متوسط الفرق {mean_edge:.2f}، وعلى بقية البكسلات {mean_flat:.2f}. "
                     f"الاستيفاء يأخذ متوسط البكسلات المجاورة، فيُنعّم الحواف أكثر من المناطق المتجانسة.")
        L.append(f"**الصورة كلها.** MSE = {q['MSE']:.2f} وPSNR = {q['PSNR']:.2f} dB وSSIM = {q['SSIM']:.3f}. وهي أقل لأن البكسلات التي لا يمكن بناؤها تُحسب أخطاء.")
        L.append("*أداة تعليمية لتجارب الرسالة، وليست جهازًا طبيًا ولا تقدّم أي ادعاء تشخيصي.*")
    return "\n\n".join(L)
