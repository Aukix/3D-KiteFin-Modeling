# 🏄 Kite Fin Studio & 3D Slicer

Parametrinen CAD-ohjelmisto kiteboard-evien suunnitteluun, 3D-mallien muokkaukseen ja suoraan G-code-viipalointiin 3D-tulostusta varten.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange.svg)
![Manifold3D](https://img.shields.io/badge/CAD-Manifold3D-success.svg)
![Trimesh](https://img.shields.io/badge/Mesh-Trimesh-lightgrey.svg)

---

## 🌟 Tärkeimmät ominaisuudet

### 1. 🏄 Parametrinen Kite-evä (CAD)
- **Aito aerodynamiikka:** NACA-siipiprofiilit (`NACA 0014`, `NACA 0012`, `NACA 0016`, `NACA 4412 Camber`, `Flat Inside`).
- **🐋 Orca Fin -kärkitaivutus:** Säädettävä siipikaari ($0^\circ - 60^\circ$) kantapään puolelle (*heel-side downforce*) poistamaan luisu kovassa kelissä ja maksimoimaan kanttauksen Big Air -ponnistuksissa.
- **Täydet kulmasäädöt:**
  - **Viistous (Sweep / Rake):** $10^\circ - 50^\circ$ (progressiivinen kaari, suora tai elliptinen D-muoto).
  - **Kallistuskulma (Cant):** $-15^\circ \dots +15^\circ$ sivuttaiskallistus.
  - **Aurauskulma (Toe-in):** $-10^\circ \dots +10^\circ$ käännösten tehostamiseen.
  - **Peilaus:** Yhden klikkauksen peilaus vastakkaista eväparia varten.
- **Tarkat kiinnitysreiät:**
  - Universaali teollisuusstandardi $38.1\text{ mm}$ ($1.5''$) tai vapaa mittasäätö.
  - Automaattinen keskitys siipiprofiilin keskiviivan sisään (ei pulttien puhkeamista kyljestä).
  - Kiinnitystyypit: M5 lieriö, $90^\circ$ uppokanta (Countersink), Counterbore-upotus ja messinkikierreholkki (heat-set insert).
- **100 % Tulostuskelpoinen:** Pohja tasoittuu automaattisesti tasoon $z = 0$, joten evä tulostuu suoraan pedille ilman tukimateriaaleja.

### 2. 🖨️ Sisäänrakennettu G-code Slicer
- Generoi valmiin tulostustiedoston suoraan 3D-tulostimelle.
- **Materiaaliprofiilit:** PETG, PLA, TPU (95A), ABS, ASA oikeilla lämpötiloilla ja nopeuksilla.
- **Tulostusprofiilit:**
  - *Kestävä (Durable)*: 80 % infill, 5 seinämää (suositus eville!)
  - *Perusmalli (Standard)*, *Kevyt (Light)*, *Tarkka (Fine)*, *Nopea (Draft)*.
- Live-arviot tulostusajasta ja filamentin massasta grammoina.

### 3. 📂 Tuo ja muokkaa malleja
- Tuo valmiit `STL`, `OBJ`, `GLB`, `PLY` tai `FBX` -tiedostot.
- Työkalut: skaalaus, siirto, pyöritys, verkon tasoitus ja origokeskitys.
- Interaktiivinen **Google `<model-viewer>` WebGL 3D -esikatselu** ja suorat STL/GLB-lataukset.

---

## 🚀 Asennus ja käyttöönotto

### Esivaatimukset
- Python 3.10 tai 3.11
- Git

### Asennusohjeet
```bash
# Kloonaa repositorio
git clone https://github.com/20titaulis/kite-fin-studio.git
cd kite-fin-studio

# Asenna riippuvuudet
pip install -r 3d_modeler/requirements.txt
```

### Käynnistys
Windowsilla voit tuplaklikata `Käynnistä 3D Modeler.bat` tai ajaa komentoriviltä:
```powershell
python 3d_modeler/app.py
```
Sovellus avautuu automaattisesti selaimeen osoitteessa `http://127.0.0.1:7860`.

---

## 📄 Lisenssi
MIT License
