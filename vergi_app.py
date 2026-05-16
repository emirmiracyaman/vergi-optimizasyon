import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
import io
import os
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF
from vergi_core import (tam_hesap, vergi_hesapla, gini_hesapla, ort_vergi_hesapla,
                        MEVCUT_ORANLAR, ESKI_SINIRLAR,
                        gelir_st_haric, gelir_dahil, hh_buyukluk, n_pay, n)
from scipy.optimize import differential_evolution, minimize, NonlinearConstraint, LinearConstraint
import time

# ============================================================
# SAYFA AYARLARI
# ============================================================
st.set_page_config(page_title="Vergi Optimizasyon Aracı", layout="wide")
st.title("🇹🇷 Türkiye Gelir Vergisi Optimizasyon Aracı")
st.caption("Gini katsayısını minimize eden optimal vergi sistemi tasarımı")

with st.expander("ℹ️ Bu araç hakkında — Amaç, Kapsam ve Kullanım Kılavuzu"):
    st.markdown("""
    ### Neden Bu Araç?

    Türkiye'de gelir eşitsizliği önemli bir sorun olmaya devam etmektedir.
    Mevcut gelir vergisi sistemi, artan oranlı yapısına rağmen eşitsizliği azaltmada yetersiz kalmaktadır.

    Bu araç, **İstanbul Teknik Üniversitesi Endüstri Mühendisliği** bitirme projesi kapsamında geliştirilmiştir.
    Temel amacı, politika yapıcılara farklı vergi yapılarının gelir dağılımı üzerindeki etkisini
    anlık olarak görebilecekleri bir **karar destek aracı** sunmaktır.

    ---

    ### Nasıl Çalışır?

    Araç, TÜİK'in 2025 Gelir ve Yaşam Koşulları Araştırması verilerini kullanır.
    20 gelir grubuna (%5'lik ventiller) ait hane geliri verileri üzerinde:

    1. **Mevcut vergi sistemi** uygulanarak baseline Gini hesaplanır
    2. Seçilen senaryoya göre **matematiksel optimizasyon** çalıştırılır
    3. Gini katsayısını minimize eden **optimal vergi yapısı** bulunur
    4. Bütçe gelir tarafsızlığı kısıtı ile vergi geliri korunur (±tolerans)

    ---

    ### Kimler Kullanabilir?

    | Kullanıcı | Amaç |
    |-----------|------|
    | 🏛️ Politika yapıcılar | Farklı vergi reformlarının etkisini test etmek |
    | 📊 Araştırmacılar | Vergi-eşitsizlik ilişkisini analiz etmek |
    | 🎓 Akademisyenler | Optimal vergi teorisini uygulamalı görmek |
    """)

baseline_gini, baseline_ort = tam_hesap(MEVCUT_ORANLAR, ESKI_SINIRLAR)


# ============================================================
# SOL PANEL
# ============================================================
with st.sidebar:
    st.header("⚙️ Parametreler")

    senaryo = st.selectbox("Senaryo", [
        "Senaryo 1 - Sadece Oranlar",
        "Senaryo 2 - Sadece Sınırlar",
        "Senaryo 3 - Joint (Oranlar + Sınırlar)",
        "Senaryo 4 - Dilim Sayısı Optimizasyonu"
    ])

    s1 = senaryo.startswith("Senaryo 1")
    s2 = senaryo.startswith("Senaryo 2")
    s3 = senaryo.startswith("Senaryo 3")
    s4 = senaryo.startswith("Senaryo 4")

    aciklamalar = {
        "Senaryo 1 - Sadece Oranlar": (
            "**Senaryo 1:** Vergi dilim sınırları mevcut haliyle sabit tutulur. "
            "Yalnızca her dilime uygulanan vergi oranları optimize edilir. "
            "Düşük gelir dilimlerindeki oranlar düşürülürken yüksek gelir "
            "dilimlerindeki oranlar artırılarak Gini katsayısı minimize edilir."
        ),
        "Senaryo 2 - Sadece Sınırlar": (
            "**Senaryo 2:** Vergi oranları sabit tutulur. "
            "Yalnızca dilim sınır değerleri (eşik noktaları) optimize edilir. "
            "Alt dilim sınırları yukarı, üst dilim sınırları aşağı çekilerek "
            "yüksek gelirlinin daha erken üst dilimlere girmesi sağlanır."
        ),
        "Senaryo 3 - Joint (Oranlar + Sınırlar)": (
            "**Senaryo 3:** Hem vergi oranları hem de dilim sınırları eş zamanlı "
            "optimize edilir. İki değişkenin birlikte optimize edilmesi genellikle "
            "en yüksek Gini iyileşmesini sağlar. Bu senaryo en kapsamlı "
            "vergi reformu tasarımını temsil eder."
        ),
        "Senaryo 4 - Dilim Sayısı Optimizasyonu": (
            "**Senaryo 4:** Mevcut 5 dilimli yapının ötesine geçilerek dilim sayısı "
            "artırılır. Daha fazla dilim, vergi sistemini gelir dağılımına karşı "
            "daha hassas ve esnek kılar. Hem oranlar hem sınırlar seçilen "
            "dilim sayısına göre optimize edilir."
        ),
    }

    with st.expander("📋 Senaryo Açıklaması"):
        st.info(aciklamalar[senaryo])

    st.markdown("---")
    st.subheader("Dilim Sayısı")
    dilim_sayisi = st.slider("Dilim sayısı", min_value=5, max_value=15,
                              value=9, disabled=not s4)

    oran_aktif = not s2
    st.markdown("---")
    st.subheader("Oran Kısıtları" + ("" if oran_aktif else " *(pasif)*"))
    min_oran      = st.slider("Min oran (%)", 5, 20, 10, disabled=not oran_aktif) / 100
    max_oran      = st.slider("Max oran (%)", 30, 60, 45, disabled=not oran_aktif) / 100
    min_oran_fark = st.slider("Oranlar arası min fark (%)", 1, 10, 3, disabled=not oran_aktif) / 100
    max_oran_fark = st.slider("Oranlar arası max fark (%)", 5, 25, 13, disabled=not oran_aktif) / 100

    sinir_aktif = not s1
    st.markdown("---")
    st.subheader("Dilim Sınırı Kısıtları" + ("" if sinir_aktif else " *(pasif)*"))
    min_sinir      = st.number_input("Min dilim sınırı (TL)", min_value=10000,
                                      max_value=200000, value=50000, step=10000,
                                      disabled=not sinir_aktif)
    son_dilim_min  = st.number_input("Son dilim minimum sınırı (TL)", min_value=500000,
                                      max_value=10000000, value=2000000, step=500000,
                                      disabled=not sinir_aktif)
    min_sinir_fark = st.number_input("Sınırlar arası min fark (TL)", min_value=10000,
                                      max_value=500000, value=100000, step=10000,
                                      disabled=not sinir_aktif)

    st.markdown("---")
    st.subheader("Bütçe Toleransı")
    butce_tolerans = st.slider("Tolerans (±%)", 0.0, 10.0, 2.0, step=0.5) / 100

    st.markdown("---")
    optimize_et = st.button("🚀 Optimize Et", type="primary", use_container_width=True)


# ============================================================
# OPTİMİZASYON FONKSİYONU
# ============================================================
def calistir_optimizasyon(senaryo_no, dilim_sayisi, min_oran, max_oran,
                           min_oran_fark, max_oran_fark,
                           min_sinir, son_dilim_min, min_sinir_fark, butce_tolerans):
    tol_alt = 1 - butce_tolerans
    tol_ust = 1 + butce_tolerans

    def ort_oran(x):   return ort_vergi_hesapla(vergi_hesapla(x, ESKI_SINIRLAR))
    def ort_sinir(x):  return ort_vergi_hesapla(vergi_hesapla(MEVCUT_ORANLAR, x))
    def ort_tam(x, k): return ort_vergi_hesapla(vergi_hesapla(x[:k], x[k:]))

    if senaryo_no == 1:
        k = 5
        def hedef(x): return gini_hesapla(vergi_hesapla(x, ESKI_SINIRLAR))
        kisitlar = [
            {'type': 'ineq', 'fun': lambda x: ort_oran(x) - baseline_ort * tol_alt},
            {'type': 'ineq', 'fun': lambda x: baseline_ort * tol_ust - ort_oran(x)},
        ]
        for i in range(k - 1):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[i+1]-x[i]-min_oran_fark})
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: max_oran_fark-(x[i+1]-x[i])})
        bounds = [(min_oran, max_oran)] * k
        kisit_butce = NonlinearConstraint(ort_oran, baseline_ort*tol_alt, baseline_ort*tol_ust)
        A = np.zeros((k-1, k))
        for i in range(k-1): A[i,i]=-1; A[i,i+1]=1
        kisit_prog = LinearConstraint(A, min_oran_fark, max_oran_fark)
        sonuc = differential_evolution(hedef, bounds,
            constraints=[kisit_butce, kisit_prog],
            seed=42, maxiter=1000, tol=1e-8, popsize=20,
            mutation=(0.5,1.5), recombination=0.9, polish=True)
        sonuc2 = minimize(hedef, sonuc.x, method='SLSQP', bounds=bounds,
                          constraints=kisitlar, options={'maxiter':1000,'ftol':1e-10})
        return sonuc2.x, ESKI_SINIRLAR

    elif senaryo_no == 2:
        k = len(MEVCUT_ORANLAR)
        def hedef(x): return gini_hesapla(vergi_hesapla(MEVCUT_ORANLAR, x))
        kisitlar = [
            {'type': 'ineq', 'fun': lambda x: ort_sinir(x) - baseline_ort * tol_alt},
            {'type': 'ineq', 'fun': lambda x: baseline_ort * tol_ust - ort_sinir(x)},
        ]
        for i in range(k-2):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[i+1]-x[i]-min_sinir_fark})
        kisit_butce = NonlinearConstraint(ort_sinir, baseline_ort*tol_alt, baseline_ort*tol_ust)
        A = np.zeros((k-2, k-1))
        for i in range(k-2): A[i,i]=-1; A[i,i+1]=1
        kisit_sinir = LinearConstraint(A, min_sinir_fark, np.inf)
        bounds = [(50000,300000),(200000,600000),(600000,1500000),(son_dilim_min, son_dilim_min*4)]
        sonuc = differential_evolution(hedef, bounds,
            constraints=[kisit_butce, kisit_sinir],
            seed=42, maxiter=1000, tol=1e-8, popsize=20,
            mutation=(0.5,1.5), recombination=0.9, polish=True)
        sonuc2 = minimize(hedef, sonuc.x, method='SLSQP', bounds=bounds,
                          constraints=kisitlar, options={'maxiter':1000,'ftol':1e-10})
        return MEVCUT_ORANLAR, sonuc2.x

    elif senaryo_no == 3:
        k = 5
        def hedef(x): return gini_hesapla(vergi_hesapla(x[:k], x[k:]))
        def ort_fn(x): return ort_tam(x, k)
        kisitlar = [
            {'type': 'ineq', 'fun': lambda x: ort_fn(x) - baseline_ort * tol_alt},
            {'type': 'ineq', 'fun': lambda x: baseline_ort * tol_ust - ort_fn(x)},
        ]
        for i in range(k-1):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[i+1]-x[i]-min_oran_fark})
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: max_oran_fark-(x[i+1]-x[i])})
        for i in range(k-2):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[k+i+1]-x[k+i]-min_sinir_fark})
        kisit_butce = NonlinearConstraint(ort_fn, baseline_ort*tol_alt, baseline_ort*tol_ust)
        toplam = (k-1)+(k-2)
        A = np.zeros((toplam, 2*k-1))
        for i in range(k-1): A[i,i]=-1; A[i,i+1]=1
        for i in range(k-2): A[k-1+i,k+i]=-1; A[k-1+i,k+i+1]=1
        alt = np.concatenate([np.full(k-1, min_oran_fark), np.full(k-2, min_sinir_fark)])
        ust = np.concatenate([np.full(k-1, max_oran_fark), np.full(k-2, np.inf)])
        kisit_yapi = LinearConstraint(A, alt, ust)
        bounds = [(min_oran,max_oran)]*k + [(50000,300000),(200000,600000),
                                             (600000,2000000),(son_dilim_min, son_dilim_min*4)]
        sonuc = differential_evolution(hedef, bounds,
            constraints=[kisit_butce, kisit_yapi],
            seed=42, maxiter=1500, tol=1e-8, popsize=25,
            mutation=(0.5,1.5), recombination=0.9, polish=True)
        sonuc2 = minimize(hedef, sonuc.x, method='SLSQP', bounds=bounds,
                          constraints=kisitlar, options={'maxiter':1000,'ftol':1e-10})
        x = sonuc2.x
        return x[:k], x[k:]

    else:
        k = dilim_sayisi
        def hedef(x): return gini_hesapla(vergi_hesapla(x[:k], x[k:]))
        def ort_fn(x): return ort_tam(x, k)
        kisitlar = [
            {'type': 'ineq', 'fun': lambda x: ort_fn(x) - baseline_ort * tol_alt},
            {'type': 'ineq', 'fun': lambda x: baseline_ort * tol_ust - ort_fn(x)},
        ]
        for i in range(k-1):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[i+1]-x[i]-min_oran_fark})
        for i in range(k-2):
            kisitlar.append({'type': 'ineq', 'fun': lambda x, i=i: x[k+i+1]-x[k+i]-min_sinir_fark})
        bounds = [(min_oran, max_oran)]*k + [(min_sinir, son_dilim_min*4)]*(k-2) + [(son_dilim_min, son_dilim_min*4)]
        x0_listesi = [
            np.concatenate([np.linspace(min_oran, max_oran, k),
                            np.linspace(min_sinir*2, son_dilim_min*2, k-1)]),
            np.concatenate([np.linspace(min_oran, max_oran*0.9, k),
                            np.linspace(min_sinir*3, son_dilim_min*2, k-1)]),
        ]
        en_iyi = None
        en_iyi_gini = np.inf
        for x0 in x0_listesi:
            sonuc = minimize(hedef, x0, method='SLSQP', bounds=bounds,
                             constraints=kisitlar, options={'maxiter':2000,'ftol':1e-10})
            if sonuc.fun < en_iyi_gini:
                en_iyi_gini = sonuc.fun
                en_iyi = sonuc
        x = en_iyi.x
        return x[:k], x[k:]


# ============================================================
# LORENZ EĞRİSİ
# ============================================================
def lorenz_egri(odenen_vergi):
    net = (gelir_dahil - odenen_vergi) / hh_buyukluk
    y   = np.sort(net)
    cg  = np.cumsum(y * n_pay) / np.sum(y * n_pay)
    cp  = np.cumsum(n_pay)
    return np.concatenate([[0], cp]), np.concatenate([[0], cg])



# ============================================================
# OTOMATİK YORUM
# ============================================================

def policy_type_tespiti(senaryo_no, min_oran, max_oran, min_oran_fark,
                         butce_tolerans, iyilesme_pct, butce_fark, dilim_sayisi):
    """Reform tipini tespit et ve etiket döndür."""

    agresif_isaretler = 0
    muhafazakar_isaretler = 0

    if butce_tolerans >= 0.05:       agresif_isaretler += 2
    elif butce_tolerans <= 0.01:     muhafazakar_isaretler += 2

    if max_oran >= 0.50:             agresif_isaretler += 2
    elif max_oran <= 0.40:           muhafazakar_isaretler += 1

    if min_oran <= 0.05:             agresif_isaretler += 1
    if min_oran_fark <= 0.02:        muhafazakar_isaretler += 1

    if senaryo_no == 4 and dilim_sayisi >= 10:
        agresif_isaretler += 1

    yuksek_fiskal_risk = abs(butce_fark) > 3.0

    if yuksek_fiskal_risk and agresif_isaretler >= 3:
        return ("🔴", "Agresif Yeniden Dağılım / Yüksek Fiskal Risk",
                "Yüksek yeniden dağılım kapasitesi ancak ciddi bütçe sapma riski "
                "tespit edildi. Seçilen parametre kombinasyonu bütçe dengesini "
                "önemli ölçüde etkileyebilir.")
    elif agresif_isaretler >= 3:
        return ("🟠", "Agresif Yeniden Dağılım Modeli",
                "Güçlü bir yeniden dağılım yapısı tespit edildi. Yüksek oran "
                "esnekliği ve geniş bütçe toleransı sisteme büyük manevra alanı "
                "tanımaktadır.")
    elif muhafazakar_isaretler >= 3:
        return ("🟢", "Muhafazakâr Reform Modeli",
                "Kısıtlayıcı bir parametre yapısı tespit edildi. Bütçe riski "
                "düşük olmakla birlikte yeniden dağılım kapasitesi sınırlı "
                "kalabilir.")
    else:
        return ("🟡", "Dengeli Yeniden Dağılım Modeli",
                "Orta düzeyde bir reform yapısı tespit edildi. Yeniden dağılım "
                "kapasitesi ve bütçe riski dengeli bir seviyededir.")


def policy_summary_olustur(senaryo_no, iyilesme_pct, butce_fark,
                            opt_gini, baseline_gini, opt_ov, baseline_ov,
                            opt_oranlar, n):
    """2-3 cümlelik executive summary üret."""

    azalan = sum(1 for f in (opt_ov - baseline_ov) if f < -10)
    artan  = sum(1 for f in (opt_ov - baseline_ov) if f > 10)

    senaryo_acik = {
        1: "yalnızca vergi oranlarının optimize edilmesiyle",
        2: "yalnızca dilim sınırlarının yeniden düzenlenmesiyle",
        3: "vergi oranları ve dilim sınırlarının eş zamanlı optimizasyonuyla",
        4: "dilim sayısı artırılarak gerçekleştirilen optimizasyonla",
    }.get(senaryo_no, "optimizasyon sonucunda")

    if iyilesme_pct >= 5:
        etki = "anlamlı ölçüde azaltılmıştır"
    elif iyilesme_pct >= 2:
        etki = "ölçülebilir biçimde azaltılmıştır"
    else:
        etki = "sınırlı düzeyde azaltılmıştır"

    if butce_fark > 0.5:
        butce_c = f"vergi gelirleri %{butce_fark:.1f} oranında artarken"
    elif butce_fark < -0.5:
        butce_c = f"vergi gelirleri %{abs(butce_fark):.1f} oranında azalırken"
    else:
        butce_c = "vergi gelirleri büyük ölçüde sabit tutulurken"

    ozet = (
        f"Bu optimizasyon, {senaryo_acik} Gini katsayısı "
        f"%{iyilesme_pct:.2f} oranında {etki} ({baseline_gini:.4f} → {opt_gini:.4f}). "
        f"{butce_c.capitalize()} yeniden dağılım etkisi ağırlıklı olarak "
        f"üst {artan} gelir grubunun vergi yükünün artırılması ve "
        f"alt {azalan} gelir grubunun yükünün hafifletilmesi yoluyla sağlanmıştır. "
        f"Sonuçlar, mevcut kısıt yapısı çerçevesinde modelin gelir eşitsizliğini "
        f"azaltma kapasitesini ortaya koymaktadır."
    )
    return ozet


def otomatik_yorum(senaryo_no, opt_oranlar, opt_sinirlar, opt_gini, opt_ort,
                   baseline_gini, baseline_ort, opt_ov, baseline_ov,
                   min_oran, max_oran, min_oran_fark, max_oran_fark,
                   min_sinir, son_dilim_min, min_sinir_fark, butce_tolerans,
                   dilim_sayisi, sure):

    yorumlar = []
    iyilesme     = baseline_gini - opt_gini
    iyilesme_pct = (iyilesme / baseline_gini) * 100
    butce_fark   = (opt_ort - baseline_ort) / baseline_ort * 100

    # ── POLICY TYPE ─────────────────────────────────────────
    emoji, etiket, aciklama = policy_type_tespiti(
        senaryo_no, min_oran, max_oran, min_oran_fark,
        butce_tolerans, iyilesme_pct, butce_fark, dilim_sayisi)

    # ── POLICY SUMMARY ──────────────────────────────────────
    ozet = policy_summary_olustur(
        senaryo_no, iyilesme_pct, butce_fark,
        opt_gini, baseline_gini, opt_ov, baseline_ov, opt_oranlar, n)

    # ── PARAMETRE YORUMLARI ──────────────────────────────────
    if butce_tolerans == 0:
        yorumlar.append(("warning", "Bütçe Toleransı",
            "Sıfır tolerans seçildi; tam gelir tarafsızlığı zorunlu kılındı. "
            "Bu kısıt optimizasyonun yeniden dağılım kapasitesini önemli ölçüde "
            "daraltmaktadır."))
    elif butce_tolerans <= 0.02:
        yorumlar.append(("info", "Bütçe Toleransı",
            f"±%{butce_tolerans*100:.1f} tolerans, bütçe gelirini büyük ölçüde "
            "korurken optimizasyona yeterli esneklik tanıyan dengeli bir seçimdir."))
    else:
        yorumlar.append(("info", "Bütçe Toleransı",
            f"±%{butce_tolerans*100:.1f} tolerans, geniş bir manevra alanı "
            "sunmakta ve daha agresif bir yeniden dağılıma olanak tanımaktadır."))

    if senaryo_no != 2:
        if min_oran <= 0.05:
            yorumlar.append(("info", "Alt Oran Sınırı",
                f"Alt oran sınırı %{min_oran*100:.0f} düzeyi, yeniden dağılım "
                "etkisini artıracak ölçüde düşük olup alt gelir gruplarının "
                "vergi yükünü önemli ölçüde hafifletebilir."))
        if max_oran >= 0.50:
            yorumlar.append(("warning", "Üst Oran Sınırı",
                f"Üst oran sınırı %{max_oran*100:.0f}, uluslararası karşılaştırmalı "
                "açıdan yüksek bir düzeydedir. Bu modelde davranışsal tepkiler "
                "(vergi kaçınma, emek arzı azalması) dikkate alınmamaktadır; "
                "gerçek reforma yansıması daha sınırlı olabilir."))
        if min_oran_fark <= 0.02:
            yorumlar.append(("warning", "Oran Fark Kısıtı",
                "Oranlar arası minimum fark yeniden dağıtım etkisini zayıflatacak "
                "ölçüde küçüktür; dilimler birbirine yakın oranlar alarak "
                "progressiviteyi sınırlayabilir."))

    if senaryo_no in [2, 3]:
        if min_sinir_fark < 50000:
            yorumlar.append(("warning", "Dilim Sınır Farkı",
                f"Dilimler arası minimum fark ({min_sinir_fark:,.0f} TL) oldukça "
                "küçüktür. Bu yapı dilim sınırlarının birbirine çok yakınlaşması "
                "riskini beraberinde getirebilir."))

    if senaryo_no == 4:
        if dilim_sayisi >= 12:
            yorumlar.append(("warning", "Dilim Sayısı",
                f"{dilim_sayisi} dilimlik yapı, OECD ortalamasının (5-7 dilim) "
                "belirgin biçimde üzerindedir. Sistem daha hassas olmakla birlikte "
                "uygulamada karmaşıklık artışına yol açabilir."))
        elif dilim_sayisi <= 5:
            yorumlar.append(("info", "Dilim Sayısı",
                f"{dilim_sayisi} dilim, mevcut sistemle aynı düzeyde olup ek "
                "esneklik kazanımı sınırlı kalacaktır."))

    # ── SONUÇ YORUMLARI ──────────────────────────────────────
    if iyilesme_pct >= 5:
        yorumlar.append(("success", "Gini Katsayısı İyileşmesi",
            f"Gini katsayısı %{iyilesme_pct:.2f} oranında geriledi "
            f"({baseline_gini:.4f} → {opt_gini:.4f}). Bu sonuç, modelin "
            "gelir eşitsizliğini anlamlı ölçüde azaltabildiğini göstermektedir."))
    elif iyilesme_pct >= 2:
        yorumlar.append(("success", "Gini Katsayısı İyileşmesi",
            f"Gini katsayısı %{iyilesme_pct:.2f} oranında geriledi "
            f"({baseline_gini:.4f} → {opt_gini:.4f}). Sonuç politika açısından "
            "anlamlı bir iyileşmeye işaret etmektedir."))
    elif iyilesme_pct >= 0:
        yorumlar.append(("warning", "Gini Katsayısı İyileşmesi",
            f"Gini katsayısı %{iyilesme_pct:.2f} oranında geriledi "
            f"({baseline_gini:.4f} → {opt_gini:.4f}). Marjinal düzeyde kalan "
            "bu iyileşme, kısıtların gevşetilmesiyle artırılabilir."))
    else:
        yorumlar.append(("error", "Gini Katsayısı",
            "Optimizasyon sonucunda Gini katsayısı kötüleşti. Parametre "
            "kombinasyonu tutarsız olabilir; kısıtlar gözden geçirilmelidir."))

    azalan = sum(1 for f in (opt_ov - baseline_ov) if f < -10)
    artan  = sum(1 for f in (opt_ov - baseline_ov) if f > 10)
    if azalan > 0 and artan > 0:
        yorumlar.append(("success", "Yeniden Dağılım Etkisi",
            f"Vergi yükü alt {azalan} gelir grubunda azalırken üst {artan} "
            "gelir grubunda artmıştır. Reform, yük transferini başarıyla "
            "gerçekleştirmiştir."))
    elif azalan > 0:
        yorumlar.append(("warning", "Yeniden Dağılım Etkisi",
            f"Alt {azalan} grup lehine vergi hafiflemesi gözlemlenmiş ancak "
            "üst grupların yükü artmamıştır. Bütçe kısıtı yeniden dağılımı "
            "sınırlamış olabilir."))

    if abs(butce_fark) < 0.5:
        yorumlar.append(("success", "Bütçe Etkisi",
            f"Vergi geliri %{butce_fark:+.2f} değişimiyle bütçe tarafsızlığı "
            "büyük ölçüde sağlanmıştır."))
    elif butce_fark > 0:
        yorumlar.append(("info", "Bütçe Etkisi",
            f"Vergi geliri %{butce_fark:.2f} artmıştır. Reform eşitsizliği "
            "azaltırken aynı zamanda gelir artırıcı bir etki doğurmuştur."))
    else:
        yorumlar.append(("warning", "Bütçe Etkisi",
            f"Vergi geliri %{abs(butce_fark):.2f} azalmıştır. Tolerans sınırı "
            "içinde kalmakla birlikte bütçe açığı riski göz önünde "
            "bulundurulmalıdır."))

    if senaryo_no != 2 and opt_oranlar[-1] >= max_oran * 0.99:
        yorumlar.append(("warning", "Üst Dilim Oranı",
            f"En yüksek vergi oranı belirlenen üst sınıra (%{max_oran*100:.0f}) "
            "dayanmıştır. Üst sınır artırılması halinde ek iyileşme "
            "sağlanabilir."))

    return emoji, etiket, aciklama, ozet, yorumlar


# ============================================================
# PDF RAPORU
# ============================================================
def pdf_olustur(senaryo, opt_oranlar, opt_sinirlar, opt_gini, opt_ort,
                baseline_gini, baseline_ort, etki_df, dilim_df,
                cp_base, cg_base, cp_opt, cg_opt):

    def tr(metin):
        s = str(metin)
        for a, b in [("ı","i"),("İ","I"),("ş","s"),("Ş","S"),
                     ("ğ","g"),("Ğ","G"),("ü","u"),("Ü","U"),
                     ("ö","o"),("Ö","O"),("ç","c"),("Ç","C"),
                     ("–","-"),("→","->")]:
            s = s.replace(a, b)
        return s

    MAVI      = (41,  128, 185)
    ACIK_MAVI = (214, 234, 248)
    YESIL     = (39,  174,  96)
    ACIK_YES  = (212, 239, 223)
    KIRMIZI   = (192,  57,  43)
    ACIK_KIR  = (250, 219, 216)
    GRI       = (127, 140, 141)
    ACIK_GRI  = (244, 246, 247)
    BEYAZ     = (255, 255, 255)
    KOYU      = (44,   62,  80)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # SAYFA 1: OZET
    pdf.add_page()
    pdf.set_fill_color(*MAVI)
    pdf.rect(0, 0, 210, 35, "F")
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(10, 8)
    pdf.cell(0, 10, "Turkiye Gelir Vergisi Optimizasyon Raporu", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_xy(10, 22)
    pdf.cell(0, 8, tr(f"Senaryo: {senaryo}"), ln=True)
    pdf.set_text_color(*KOYU)
    pdf.ln(8)

    metrikler = [
        ("Baseline Gini",     f"{baseline_gini:.4f}",                          ACIK_GRI,  KOYU),
        ("Optimal Gini",      f"{opt_gini:.4f}",                               ACIK_YES,  YESIL),
        ("Gini Iyilesme (%)", f"%{(baseline_gini-opt_gini)/baseline_gini*100:.2f}", ACIK_YES, YESIL),
        ("Baseline Ort.Vergi",f"{baseline_ort:,.0f} TL",                       ACIK_GRI,  KOYU),
        ("Yeni Ort.Vergi",    f"{opt_ort:,.0f} TL",                            ACIK_MAVI, MAVI),
        ("Butce Farki",       f"{((opt_ort-baseline_ort)/baseline_ort)*100:+.2f}%",
                              ACIK_KIR if opt_ort > baseline_ort else ACIK_YES,
                              KIRMIZI  if opt_ort > baseline_ort else YESIL),
    ]
    kutu_w, kutu_h = 60, 22
    x0, y0 = 15, pdf.get_y()
    for idx, (baslik, deger, bg, fg) in enumerate(metrikler):
        col = idx % 3
        row = idx // 3
        x = x0 + col * (kutu_w + 5)
        y = y0 + row * (kutu_h + 5)
        pdf.set_fill_color(*bg)
        pdf.set_draw_color(*GRI)
        pdf.rect(x, y, kutu_w, kutu_h, "FD")
        pdf.set_text_color(*GRI)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_xy(x+2, y+3)
        pdf.cell(kutu_w-4, 5, baslik, ln=True)
        pdf.set_text_color(*fg)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_xy(x+2, y+9)
        pdf.cell(kutu_w-4, 8, deger)
    pdf.set_text_color(*KOYU)
    pdf.set_y(y0 + 2*(kutu_h+5) + 10)

    # Lorenz grafigi
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([0,1],[0,1], 'k--', linewidth=1, label='Tam Esitlik')
    ax.plot(cp_base, cg_base, color='#e74c3c', linewidth=2,
            label=f'Mevcut (Gini={baseline_gini:.4f})')
    cp_int = np.linspace(0, 1, len(cp_opt))
    cg_base_int = np.interp(cp_int, cp_base, cg_base)
    ax.fill_between(cp_opt, cg_base_int, cg_opt, alpha=0.25,
                    color='#27ae60', label='Iyilesme alani')
    ax.plot(cp_opt, cg_opt, color='#27ae60', linewidth=2,
            label=f'Optimal (Gini={opt_gini:.4f})')
    ax.set_xlabel("Nufus Payi"); ax.set_ylabel("Gelir Payi")
    ax.set_title("Lorenz Egrisi Karsilastirmasi")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    y_lor = pdf.get_y()
    if y_lor > 180:
        pdf.add_page()
    pdf.set_fill_color(*MAVI)
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica","B",12)
    pdf.set_x(15)
    pdf.cell(180, 8, "  Lorenz Egrisi", fill=True, ln=True)
    pdf.set_text_color(*KOYU)
    pdf.image(buf, x=15, y=pdf.get_y()+2, w=175)
    pdf.set_y(pdf.get_y() + 95)

    # SAYFA 2: VERGİ DİLİM TABLOSU
    pdf.add_page()
    pdf.set_fill_color(*MAVI)
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica","B",14)
    pdf.set_x(15)
    pdf.cell(180, 10, "  Vergi Dilim Karsilastirmasi", fill=True, ln=True)
    pdf.set_text_color(*KOYU)
    pdf.ln(4)

    cols = [("Dilim",15),("Aralik",75),("Eski Oran",25),("Yeni Oran",25),("Fark",25)]
    pdf.set_fill_color(*MAVI)
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica","B",9)
    pdf.set_x(15)
    for baslik, w in cols:
        pdf.cell(w, 8, baslik, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica","",9)
    for i, (_, row) in enumerate(dilim_df.iterrows()):
        fark_str = tr(row["Fark"])
        try:
            fark_val = float(fark_str.replace("%","").replace("+",""))
            fill_color = ACIK_YES if fark_val < 0 else (ACIK_KIR if fark_val > 0 else BEYAZ)
            fark_color = YESIL if fark_val < 0 else (KIRMIZI if fark_val > 0 else KOYU)
        except:
            fill_color = ACIK_GRI if i%2==0 else BEYAZ
            fark_color = KOYU
        pdf.set_fill_color(*fill_color)
        pdf.set_text_color(*KOYU)
        pdf.set_x(15)
        pdf.cell(15, 7, tr(row["Dilim"]), border=1, fill=True, align="C")
        pdf.cell(75, 7, tr(row["Yeni Aralik"]), border=1, fill=True)
        pdf.cell(25, 7, tr(row["Eski Oran"]), border=1, fill=True, align="C")
        pdf.cell(25, 7, tr(row["Yeni Oran"]), border=1, fill=True, align="C")
        pdf.set_text_color(*fark_color)
        pdf.cell(25, 7, fark_str, border=1, fill=True, align="C")
        pdf.set_text_color(*KOYU)
        pdf.ln()

    # SAYFA 3: ETKİ ANALİZİ
    pdf.add_page()
    pdf.set_fill_color(*MAVI)
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica","B",14)
    pdf.set_x(15)
    pdf.cell(180, 10, "  Gelir Grubu Etki Analizi", fill=True, ln=True)
    pdf.set_text_color(*KOYU)
    pdf.ln(2)
    pdf.set_font("Helvetica","I",8)
    pdf.set_text_color(*GRI)
    pdf.set_x(15)
    pdf.cell(0, 6, "Yesil: vergi azaldi  |  Kirmizi: vergi artti", ln=True)
    pdf.set_text_color(*KOYU)
    pdf.ln(2)

    ecols = [("Grup",15),("Hane Geliri",40),("Eski Vergi",38),("Yeni Vergi",38),("Fark",38)]
    pdf.set_fill_color(*MAVI)
    pdf.set_text_color(*BEYAZ)
    pdf.set_font("Helvetica","B",9)
    pdf.set_x(15)
    for baslik, w in ecols:
        pdf.cell(w, 8, baslik, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica","",8)
    for i, (_, row) in enumerate(etki_df.iterrows()):
        fark_str = tr(row["Fark"])
        try:
            fark_val = int(fark_str.replace("+","").replace(" TL","").replace(",","").replace(".",""))
            fill_color = ACIK_YES if fark_val <= 0 else ACIK_KIR
            fark_color = YESIL if fark_val <= 0 else KIRMIZI
        except:
            fill_color = ACIK_GRI if i%2==0 else BEYAZ
            fark_color = KOYU
        pdf.set_fill_color(*fill_color)
        pdf.set_text_color(*KOYU)
        pdf.set_x(15)
        pdf.cell(15, 6, tr(row["Grup"]),        border=1, fill=True, align="C")
        pdf.cell(40, 6, tr(row["Hane Geliri"]), border=1, fill=True, align="R")
        pdf.cell(38, 6, tr(row["Eski Vergi"]),  border=1, fill=True, align="R")
        pdf.cell(38, 6, tr(row["Yeni Vergi"]),  border=1, fill=True, align="R")
        pdf.set_text_color(*fark_color)
        pdf.cell(38, 6, fark_str, border=1, fill=True, align="R")
        pdf.set_text_color(*KOYU)
        pdf.ln()

    return bytes(pdf.output())


# ============================================================
# SEKMELER
# ============================================================
tab1, tab2 = st.tabs(["🔧 Optimizasyon", "📈 Duyarlılık Analizi"])

# ============================================================
# TAB 1: OPTİMİZASYON
# ============================================================
with tab1:
    if not optimize_et:
        st.info("Sol panelden parametreleri ayarlayın ve **Optimize Et** butonuna basın.")
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline Gini", f"{baseline_gini:.4f}")
        col2.metric("Baseline Ort. Vergi", f"{baseline_ort:,.0f} TL")
        col3.metric("Mevcut Dilim Sayısı", "5")

        st.subheader("Mevcut Vergi Sistemi")
        tam = np.concatenate([[0], ESKI_SINIRLAR, [np.inf]])
        rows = []
        for i in range(5):
            aralik = (f"{tam[i]:,.0f} TL ve üzeri" if np.isinf(tam[i+1])
                      else f"{tam[i]:,.0f} – {tam[i+1]:,.0f} TL")
            rows.append({"Dilim": i+1, "Gelir Aralığı": aralik,
                         "Oran": f"%{MEVCUT_ORANLAR[i]*100:.0f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    else:
        senaryo_no = int(senaryo[8])
        t0 = time.time()
        with st.spinner("Optimizasyon çalışıyor, lütfen bekleyin..."):
            opt_oranlar, opt_sinirlar = calistir_optimizasyon(
                senaryo_no, dilim_sayisi, min_oran, max_oran,
                min_oran_fark, max_oran_fark,
                min_sinir, son_dilim_min, min_sinir_fark, butce_tolerans)
        sure = time.time() - t0

        baseline_ov = vergi_hesapla(MEVCUT_ORANLAR, ESKI_SINIRLAR)
        opt_ov      = vergi_hesapla(opt_oranlar, opt_sinirlar)
        opt_gini    = gini_hesapla(opt_ov)
        opt_ort     = ort_vergi_hesapla(opt_ov)
        iyilesme    = baseline_gini - opt_gini

        st.caption(f"⏱️ Optimizasyon {sure:.1f} saniyede tamamlandı.")

        st.subheader("📊 Sonuçlar")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Baseline Gini", f"{baseline_gini:.4f}")
        col2.metric("Optimal Gini", f"{opt_gini:.4f}",
                    delta=f"{-iyilesme:.4f}", delta_color="inverse")
        col3.metric("Gini İyileşme (%)", f"%{(iyilesme/baseline_gini)*100:.2f}")
        col4.metric("Mevcut Ort. Vergi", f"{baseline_ort:,.0f} TL")
        col5.metric("Yeni Ort. Vergi", f"{opt_ort:,.0f} TL",
                    delta=f"{opt_ort - baseline_ort:+,.0f} TL")

        st.markdown("---")
        col_tablo, col_grafik = st.columns([1, 1])

        with col_tablo:
            st.subheader("Vergi Dilim Karşılaştırması")
            tam_eski = np.concatenate([[0], ESKI_SINIRLAR, [np.inf]])
            tam_yeni = np.concatenate([[0], opt_sinirlar, [np.inf]])
            k = len(opt_oranlar)
            dilim_rows = []

            if senaryo_no == 2:
                # Sadece sınırlar: eski ve yeni dilim göster, oran tek kolon
                for i in range(k):
                    eski_aralik = (f"{tam_eski[i]:,.0f} TL ve üzeri" if np.isinf(tam_eski[i+1])
                                   else f"{tam_eski[i]:,.0f} – {tam_eski[i+1]:,.0f} TL")
                    yeni_aralik = (f"{tam_yeni[i]:,.0f} TL ve üzeri" if np.isinf(tam_yeni[i+1])
                                   else f"{tam_yeni[i]:,.0f} – {tam_yeni[i+1]:,.0f} TL")
                    dilim_rows.append({
                        "Dilim": i+1,
                        "Eski Aralik": eski_aralik,
                        "Yeni Aralik": yeni_aralik,
                        "Oran": f"%{opt_oranlar[i]*100:.0f}",
                    })
            else:
                # Senaryo 1, 3, 4: eski dilim + eski oran + yeni dilim + yeni oran + fark
                for i in range(k):
                    eski_aralik = (f"{tam_eski[i]:,.0f} TL ve üzeri" if i < len(ESKI_SINIRLAR)+1 and np.isinf(tam_eski[i+1])
                                   else (f"{tam_eski[i]:,.0f} – {tam_eski[i+1]:,.0f} TL"
                                         if i < len(ESKI_SINIRLAR)+1 else "—"))
                    yeni_aralik = (f"{tam_yeni[i]:,.0f} TL ve üzeri" if np.isinf(tam_yeni[i+1])
                                   else f"{tam_yeni[i]:,.0f} – {tam_yeni[i+1]:,.0f} TL")
                    eski_oran = f"%{MEVCUT_ORANLAR[i]*100:.0f}" if i < len(MEVCUT_ORANLAR) else "—"
                    fark = ((opt_oranlar[i] - MEVCUT_ORANLAR[i]) * 100
                            if i < len(MEVCUT_ORANLAR) else 0)
                    dilim_rows.append({
                        "Dilim": i+1,
                        "Eski Aralik": eski_aralik,
                        "Eski Oran": eski_oran,
                        "Yeni Aralik": yeni_aralik,
                        "Yeni Oran": f"%{opt_oranlar[i]*100:.1f}",
                        "Fark": f"{fark:+.1f}%"
                    })

            dilim_df = pd.DataFrame(dilim_rows)
            st.dataframe(dilim_df, use_container_width=True, hide_index=True)

            st.subheader("Gelir Grubu Etki Analizi")
            etki_rows = []
            for i in range(n):
                etki_rows.append({
                    "Grup": f"%{(i+1)*5}",
                    "Hane Geliri": f"{gelir_st_haric[i]:,.0f} TL",
                    "Eski Vergi": f"{baseline_ov[i]:,.0f} TL",
                    "Yeni Vergi": f"{opt_ov[i]:,.0f} TL",
                    "Fark": f"{opt_ov[i]-baseline_ov[i]:+,.0f} TL"
                })
            etki_df = pd.DataFrame(etki_rows)
            st.dataframe(etki_df, use_container_width=True, hide_index=True)

        with col_grafik:
            st.subheader("Lorenz Eğrisi")
            cp_base, cg_base = lorenz_egri(baseline_ov)
            cp_opt,  cg_opt  = lorenz_egri(opt_ov)

            fig_lorenz = go.Figure()
            fig_lorenz.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                name='Tam Eşitlik', line=dict(dash='dash', color='gray', width=1)))
            fig_lorenz.add_trace(go.Scatter(x=cp_base, y=cg_base, mode='lines',
                name=f'Mevcut (Gini={baseline_gini:.4f})',
                line=dict(color='red', width=2)))
            fig_lorenz.add_trace(go.Scatter(x=cp_opt, y=cg_opt, mode='lines',
                name=f'Optimal (Gini={opt_gini:.4f})',
                line=dict(color='green', width=2),
                fill='tonexty', fillcolor='rgba(0,200,0,0.15)'))
            fig_lorenz.update_layout(
                xaxis_title="Nüfus Payı", yaxis_title="Gelir Payı",
                height=380, margin=dict(t=10),
                legend=dict(x=0.01, y=0.99))
            st.plotly_chart(fig_lorenz, use_container_width=True)

            st.subheader("Gelir Grubuna Göre Vergi Farkı")
            farklar = opt_ov - baseline_ov
            renkler = ['#2ecc71' if f <= 0 else '#e74c3c' for f in farklar]
            gruplar = [f"%{(i+1)*5}" for i in range(n)]
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(x=gruplar, y=farklar, marker_color=renkler))
            fig_bar.add_hline(y=0, line_dash="dash", line_color="black", line_width=1)
            fig_bar.update_layout(
                xaxis_title="Gelir Grubu", yaxis_title="Vergi Farkı (TL)",
                height=350, margin=dict(t=10))
            st.plotly_chart(fig_bar, use_container_width=True)

            # --- Otomatik Yorum ---
            st.markdown("---")
            st.subheader("🧠 Politika Zekası Katmanı")

            emoji, etiket, aciklama, ozet, yorumlar = otomatik_yorum(
                senaryo_no, opt_oranlar, opt_sinirlar, opt_gini, opt_ort,
                baseline_gini, baseline_ort, opt_ov, baseline_ov,
                min_oran, max_oran, min_oran_fark, max_oran_fark,
                min_sinir, son_dilim_min, min_sinir_fark, butce_tolerans,
                dilim_sayisi, sure)

            # Policy Type kutusu
            st.markdown(f"""
            <div style="border:2px solid #2c3e50; border-radius:10px;
                        padding:16px 20px; margin-bottom:16px;
                        background:#f8f9fa;">
                <div style="font-size:13px; color:#7f8c8d;
                            font-weight:600; letter-spacing:1px;
                            text-transform:uppercase; margin-bottom:4px;">
                    Tespit Edilen Reform Tipi
                </div>
                <div style="font-size:20px; font-weight:700;
                            color:#2c3e50; margin-bottom:6px;">
                    {emoji} {etiket}
                </div>
                <div style="font-size:13px; color:#555;">
                    {aciklama}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Policy Summary
            st.markdown(f"""
            <div style="border-left:4px solid #2980b9; padding:12px 16px;
                        background:#eaf4fc; border-radius:0 8px 8px 0;
                        margin-bottom:16px;">
                <div style="font-size:12px; color:#2980b9; font-weight:700;
                            letter-spacing:1px; margin-bottom:6px;">
                    REFORM ÖZETİ
                </div>
                <div style="font-size:13px; color:#2c3e50; line-height:1.6;">
                    {ozet}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Detay yorumlar
            st.markdown("**Detaylı Değerlendirme**")
            for tip, baslik, metin in yorumlar:
                if tip == "success":
                    st.success(f"**{baslik}:** {metin}")
                elif tip == "warning":
                    st.warning(f"**{baslik}:** {metin}")
                elif tip == "error":
                    st.error(f"**{baslik}:** {metin}")
                else:
                    st.info(f"**{baslik}:** {metin}")

            st.markdown("---")
            pdf_bytes = pdf_olustur(
                senaryo, opt_oranlar, opt_sinirlar,
                opt_gini, opt_ort, baseline_gini, baseline_ort,
                etki_df, dilim_df, cp_base, cg_base, cp_opt, cg_opt)
            st.download_button(
                label="📄 PDF Raporu İndir",
                data=pdf_bytes,
                file_name=f"vergi_optimizasyon_{senaryo_no}.pdf",
                mime="application/pdf")


# ============================================================
# TAB 2: DUYARLILIK ANALİZİ
# ============================================================
with tab2:
    st.subheader("📈 Duyarlılık Analizi")
    st.markdown("""
    Seçilen parametrenin belirli bir aralıkta değiştirilmesiyle optimal Gini'nin
    nasıl değiştiğini gösterir. Her nokta için ayrı optimizasyon çalışır.
    """)

    col_ayar, col_sonuc = st.columns([1, 2])

    with col_ayar:
        st.markdown("**Analiz Ayarları**")

        duy_senaryo = st.selectbox("Senaryo", [
            "Senaryo 1 - Sadece Oranlar",
            "Senaryo 2 - Sadece Sınırlar",
            "Senaryo 3 - Joint (Oranlar + Sınırlar)",
        ], key="duy_sen")
        duy_senaryo_no = int(duy_senaryo[8])

        parametre = st.selectbox("Analiz edilecek parametre", [
            "Bütçe Toleransı (%)",
            "Min Oran (%)",
            "Max Oran (%)",
            "Oranlar Arası Min Fark (%)",
            "Sınırlar Arası Min Fark (TL)",
        ])

        col_a, col_b = st.columns(2)
        with col_a:
            p_min = st.number_input("Başlangıç değeri", value=0.0 if "Tolerans" in parametre or "Fark" in parametre and "TL" not in parametre else (50000.0 if "TL" in parametre else 5.0))
        with col_b:
            p_max = st.number_input("Bitiş değeri", value=5.0 if "Tolerans" in parametre or "Fark" in parametre and "TL" not in parametre else (300000.0 if "TL" in parametre else 45.0))

        n_nokta = st.slider("Nokta sayısı", min_value=3, max_value=10, value=5)
        st.warning(f"⚠️ {n_nokta} optimizasyon çalışacak, biraz zaman alabilir.")

        duy_calistir = st.button("📊 Analizi Çalıştır", type="primary", use_container_width=True)

    with col_sonuc:
        if duy_calistir:
            degerler = np.linspace(p_min, p_max, n_nokta)
            gini_sonuclari = []
            progress = st.progress(0, text="Hesaplanıyor...")

            for idx, deger in enumerate(degerler):
                # Sabit varsayılan parametreler
                p = {
                    "butce_tolerans": 0.02,
                    "min_oran": 0.10,
                    "max_oran": 0.45,
                    "min_oran_fark": 0.03,
                    "max_oran_fark": 0.13,
                    "min_sinir": 50000,
                    "son_dilim_min": 2000000,
                    "min_sinir_fark": 100000,
                    "dilim_sayisi": 5,
                }

                # Seçilen parametreyi değiştir
                if parametre == "Bütçe Toleransı (%)":
                    p["butce_tolerans"] = deger / 100
                elif parametre == "Min Oran (%)":
                    p["min_oran"] = deger / 100
                elif parametre == "Max Oran (%)":
                    p["max_oran"] = deger / 100
                elif parametre == "Oranlar Arası Min Fark (%)":
                    p["min_oran_fark"] = deger / 100
                elif parametre == "Sınırlar Arası Min Fark (TL)":
                    p["min_sinir_fark"] = int(deger)

                try:
                    opt_o, opt_s = calistir_optimizasyon(
                        duy_senaryo_no, p["dilim_sayisi"],
                        p["min_oran"], p["max_oran"],
                        p["min_oran_fark"], p["max_oran_fark"],
                        p["min_sinir"], p["son_dilim_min"],
                        p["min_sinir_fark"], p["butce_tolerans"])
                    g = gini_hesapla(vergi_hesapla(opt_o, opt_s))
                except:
                    g = np.nan

                gini_sonuclari.append(g)
                progress.progress((idx+1)/n_nokta,
                                  text=f"Hesaplanıyor... {idx+1}/{n_nokta}")

            progress.empty()

            # Grafik
            gecerli = [(d, g) for d, g in zip(degerler, gini_sonuclari)
                       if not np.isnan(g)]
            if gecerli:
                x_vals = [v[0] for v in gecerli]
                y_vals = [v[1] for v in gecerli]

                fig_duy = go.Figure()
                fig_duy.add_hline(y=baseline_gini, line_dash="dash",
                                  line_color="red", annotation_text="Baseline Gini")
                fig_duy.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode='lines+markers',
                    line=dict(color='#2980b9', width=2),
                    marker=dict(size=8, color='#2980b9'),
                    name="Optimal Gini"))
                fig_duy.update_layout(
                    xaxis_title=parametre,
                    yaxis_title="Optimal Gini Katsayısı",
                    height=400,
                    title=f"{parametre} → Optimal Gini İlişkisi ({duy_senaryo})")
                st.plotly_chart(fig_duy, use_container_width=True)

                # Sonuç tablosu
                tablo = pd.DataFrame({
                    parametre: [f"{d:.2f}" for d in x_vals],
                    "Optimal Gini": [f"{g:.4f}" for g in y_vals],
                    "İyileşme": [f"{baseline_gini-g:.4f}" for g in y_vals],
                    "İyileşme (%)": [f"%{(baseline_gini-g)/baseline_gini*100:.2f}" for g in y_vals],
                })
                st.dataframe(tablo, use_container_width=True, hide_index=True)

                # Duyarlılık yorumu
                st.markdown("---")
                st.markdown("**📝 Duyarlılık Değerlendirmesi**")

                min_g   = min(y_vals)
                max_g   = max(y_vals)
                aralik  = max_g - min_g
                min_idx = y_vals.index(min_g)
                min_x   = x_vals[min_idx]

                # Eğri şeklini tespit et
                if aralik < 0.001:
                    egri_tipi = "duz"
                elif y_vals[-1] < y_vals[0]:
                    egri_tipi = "azalan"
                elif y_vals[-1] > y_vals[0]:
                    egri_tipi = "artan"
                elif min_idx not in [0, len(y_vals)-1]:
                    egri_tipi = "u_sekli"
                else:
                    egri_tipi = "diger"

                if egri_tipi == "duz":
                    st.info(
                        f"**Sınırlı Etki:** Seçilen parametre aralığında "
                        f"({p_min:.1f} – {p_max:.1f}) Gini katsayısı "
                        f"yalnızca {aralik:.4f} değişmiştir. "
                        f"Bu parametre, mevcut kısıt yapısı altında "
                        f"eşitsizlik üzerinde sınırlı belirleyiciliğe sahiptir.")

                elif egri_tipi == "azalan":
                    st.success(
                        f"**Tutarlı İyileşme:** Parametre artışıyla birlikte "
                        f"Gini katsayısı {max_g:.4f}'ten {min_g:.4f}'e gerilemiştir "
                        f"(%{(max_g-min_g)/max_g*100:.2f} iyileşme). "
                        f"En düşük eşitsizlik {min_x:.2f} değerinde elde edilmiştir. "
                        f"Parametre artışının yeniden dağılım kapasitesini "
                        f"artırdığı gözlemlenmektedir.")

                elif egri_tipi == "artan":
                    st.warning(
                        f"**Ters Etki:** Parametre artışıyla birlikte "
                        f"Gini katsayısı {min_g:.4f}'ten {max_g:.4f}'e yükselmiştir. "
                        f"Bu parametre için daha düşük değerler tercih edilmelidir. "
                        f"En iyi sonuç {min_x:.2f} değerinde elde edilmiştir.")

                elif egri_tipi == "u_sekli":
                    st.info(
                        f"**Optimal Nokta Tespit Edildi:** Gini katsayısı "
                        f"parametre değeri {min_x:.2f} iken minimum düzeye "
                        f"({min_g:.4f}) ulaşmıştır. Bu noktanın ötesinde "
                        f"ya da gerisinde eşitsizlik artış eğilimi göstermektedir. "
                        f"Politika tasarımında {min_x:.2f} civarındaki değerler "
                        f"tercih edilmelidir.")

                else:
                    st.info(
                        f"**Değerlendirme:** En düşük Gini katsayısı "
                        f"({min_g:.4f}), parametre değeri {min_x:.2f} iken "
                        f"elde edilmiştir. Analiz aralığındaki toplam "
                        f"Gini değişimi {aralik:.4f} olarak hesaplanmıştır.")

            else:
                st.error("Hiçbir nokta için geçerli sonuç bulunamadı. Parametreleri kontrol edin.")
        else:
            st.info("Sol taraftan parametreleri ayarlayın ve **Analizi Çalıştır** butonuna basın.")