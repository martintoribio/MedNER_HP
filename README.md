# MedNER · Entitate biomedikoen detekzioa eta sailkapena

**Martin Toribio** · Hizkuntzaren Prozesamendua · 2026–2027

[MedMentions](https://github.com/chanzuckerberg/MedMentions) corpusaren bertsio osoa erabili dut bi galdera aztertzeko. **Z1ean**, zein ereduk detektatzen ditu hobeto aipamen biomedikoak, BERTek ala BiomedBERTek? **Z2n**, etiketa semantiko zehatzagoekin entrenatzeak laguntzen al dio BiomedBERTi aipamenen mugak identifikatzen?

## Exekuzio-ordena

**Emaitzak ikusteko**, nahikoa da koadernoak GitHuben irekitzea. Taulak eta grafikoak gordeta daude.

**Esperimentuak errepikatzeko**, ireki koadernoak Google Colaben eta erabili Google Driveko kontu bera lauretako fitxategiak gordetzeko. Lehen koadernorako CPUa nahikoa da. Gainerakoetan, hautatu **NVIDIA T4 GPUa**. Exekutatu koadernoak ordena honetan eta bakoitzeko gelaxkak goitik behera.

| Urratsa | Koadernoa | Eginkizuna |
|---|---|---|
| 1 | `1_data_preparation.ipynb` | Corpusa deskargatu, banaketa ofiziala egiaztatu eta BIO etiketak prestatu. |
| 2 | `2_Z1_training.ipynb` | BERT eta BiomedBERT doitu, konfigurazio onenak hautatu eta G1 beste bi hazirekin entrenatu. |
| 3 | `3_Z2_training.ipynb` | [SemGroups.txt](https://www.nlm.nih.gov/research/umls/knowledge_sources/semantic_network/SemGroups.txt) erabiliz UMLSko motak taldekatu eta G2 eta G3 entrenatu. |
| 4 | `4_final_evaluation.ipynb` | Test multzoko emaitzak alderatu, grafikoak sortu eta erroreak eskuz aztertu. |

### Google Driveko karpetak

Eman Colabi Google Drive erabiltzeko baimena. Lau koadernoek karpeta hau erabiltzen dute.

```text
/content/drive/MyDrive/Colab Notebooks/HP/Trabajo MedNER/
```

- `data/` · Lehen koadernoak prestatutako datuak.
- `models/Z1/` eta `models/Z2/` · Entrenatutako ereduak eta tokenizatzaileak.
- `results/Z1/` eta `results/Z2/` · Epoka bakoitzeko neurriak eta hautatutako ereduen kokapenak.
- `results/final/` · Test multzoko emaitzak, iragarpenak, grafikoak eta eskuzko anotazioak.

**Laugarren koadernoak entrenatutako ereduak behar ditu.** Mantendu ereduak jatorrizko karpetetan, CSV fitxategietako `best_checkpoint` eremuak bide absolutuak gordetzen baititu.

## Esperimentuen konfigurazioa

**Z1** · [BERT](https://huggingface.co/google-bert/bert-base-uncased) eta [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract) alderatzeko, 42ko hazia eta hiru ikasketa-tasa erabili ditut (`2e-5`, `3e-5` eta `5e-5`). Bi ereduek `3e-5` tasarekin lortu dute F1 baliorik altuena garapen-multzoan.

**Z2** · Z1eko BiomedBERT berrerabili dut G1erako. Hiru konfigurazioetan `3e-5` ikasketa-tasa eta **42, 43 eta 44** haziak erabili ditut.

Bi esperimentuetan, 3 epoka eta 16 esaldiko sortak erabili ditut, `weight_decay=0.01` ezarrita. Garapen-multzoko F1 mikroaren arabera hautatu dut epokarik onena.

### Liburutegiak

Entrenamenduan eta ebaluazioan Python 3.13 erabili dut. Lehen kode-gelaxkak liburutegiak instalatzen ditu. Lau koadernoetan `transformers==5.5.4` eta `huggingface-hub==1.33.0` finkatu ditut. Laugarrenean, `seqeval==1.2.2` ere bai.

<details>
<summary>Nola egiaztatu Colabeko saioko gainerako bertsioak?</summary>

Gainerako bertsioak saioaren arabera alda daitezke. Instalazioaren ondoren, exekutatu komando hau aparteko gelaxka batean.

```python
!pip list | grep -Ei '^(torch|transformers|huggingface[-_]hub|accelerate|datasets|seqeval|numpy|pandas|matplotlib|jedi) '
```

</details>

## Erroreen eskuzko analisia

Laugarren koadernoko 9. atalean 20 errore aukeratu ditut ausaz sistema bakoitzeko (BERT, G1, G2 eta G3), 42ko haziarekin. Guztira, 80 kasu sailkatu ditut.

- **Jatorrizko analisia erreproduzitzeko**, kopiatu betetako `erroreak_eskuz.csv` fitxategia Driveko `results/final/` karpetara 9. atala exekutatu aurretik. Koadernoak dagoeneko sailkatutako kasuak saltatzen ditu.
- **Iragarpen berriak aztertzeko**, eraman aurreko CSV fitxategia beste karpeta batera 9. atala hasi aurretik. Erabili `p` (muga okerra), `m` (galdutako aipamena), `s` (gehiegizko iragarpena) edo `t` (mota okerra, G2n eta G3n soilik). `q` sakatuta, lana eten eta gero jarrai daiteke.

## Emaitza nagusiak

Z1ean, 42ko haziarekin, BiomedBERTek **72,69** F1 puntu lortu ditu test multzoan eta BERTek **70,72**. Z2ko taulan hiru hazien batezbestekoa eta desbideratze estandarra jaso ditut (0–100 eskalan).

| Sistema | Entrenamenduko etiketak | F1 jatorrizko etiketekin | F1 mugak soilik ebaluatuta (MED) |
|---|---|---:|---:|
| G1 | MED klase bakarra | 72,42 ± 0,24 | **72,42 ± 0,24** |
| G2 | UMLSko 15 talde semantikoak | 61,90 ± 0,11 | 71,78 ± 0,15 |
| G3 | UMLSko mota semantikoak eta `UnknownType` | 55,42 ± 0,15 | 71,07 ± 0,17 |

Mugak soilik ebaluatzean, hiru sistemak 70.274 aipamen berberekin alderatu ditut. **G1ek lortu du emaitzarik onena hiru hazietan.** Klase bakoitzeko neurriak `results/final/` karpetako `*_klaseak.csv` fitxategietan daude, eta hiru hazien laburpena `hazien_laburpena.csv` fitxategian.
