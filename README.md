# Wykrywanie zmian zabudowy (LEVIR-CD+)

Kod do pracy inżynierskiej "System georeferencyjny do wykrywania zmian zabudowy na obrazach
satelitarnych z wykorzystaniem sieci neuronowych".

## Zawartość repozytorium

- `configs/` - konfiguracja danych (`data.yaml`) i uczenia (`train.yaml`)
- `data/splits/` - podział train/val/test (CSV) i statystyki normalizacji
- `src/` - kod: kontrola danych, podział, modele, uczenie, ocena, wnioskowanie, obsługa GeoTIFF
- `app/demo.py` - demonstrator (Streamlit)
- `runs/<przebieg>/` - konfiguracja, historia uczenia i wyniki oceny każdego przebiegu (bez wag)
- `outputs/` - raport danych, zestawienia wyników, test rozdzielczości, testy demonstratora
- `docs/bibliografia.bib` - źródła z notatkami weryfikacyjnymi

Repozytorium nie zawiera danych LEVIR-CD+ (licencja tylko do celów akademickich), wag modeli ani plików GeoTIFF.
Zbiór należy rozpakować tak, aby istniały katalogi `LEVIR-CD+\LEVIR-CD+\train\{A,B,label}` i `...\test\{A,B,label}`.

Moduły w `src/`:

- `data_check.py` - kontrola jakości i statystyki zbioru
- `make_splits.py` - podział train/val/test i statystyki normalizacji (tylko z train)
- `check_split.py` - test permutacyjny oficjalnego podziału, sąsiedztwo kafli
- `transforms.py`, `dataset.py` - augmentacje wspólne dla T1/T2/maski, Dataset PyTorch
- `check_loader.py` - sprawdzenie Dataset/DataLoader przed uczeniem
- `models.py`, `test_models.py` - warianty sieci i ich test
- `losses.py`, `metrics.py` - funkcje straty, miary liczone globalnie po pikselach, dobór progu
- `train.py`, `evaluate.py` - uczenie, ocena na teście (próg z walidacji), mapy błędów, TTA i zespół modeli
- `summarize_runs.py` - zestawienie wszystkich przebiegów (średnia i odchylenie po ziarnach)
- `export_model.py` - plik modelu końcowego (jedna sieć albo zespół) z normalizacją i progiem
- `geo.py`, `predict.py`, `test_predict.py` - odczyt i kontrola pary obrazów, okno przesuwne, zapis wyników, testy
- `radiometry.py` - wyrównanie kolorów T1 do T2 (eksperyment E5, odrzucony)
- `eval_resolution.py` - ocena na zbiorze testowym zmniejszonym do 0,6-2 m/piksel
- `download_maxar.py`, `download_geoportal.py` - pobieranie przykładowych par GeoTIFF
- `visualize_*.py` - rysunki do pracy

## Instalacja (Windows, PowerShell, katalog GEOREF)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# PyTorch osobno, w wersji dla posiadanej karty albo CPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Demonstrator

Do samego uruchomienia demonstratora nie są potrzebne dane uczące, wystarczy plik modelu
`models\model_koncowy.pt` (zespół trzech sieci, 240 epok, próg 0,345). Plik jest dołączony do
wydania v1.0: https://github.com/d0m1n1618/Georeferencing-System/releases/tag/v1.0
(SHA-256 eebb4e674c63a11afb020d57a73652c5081e77ae543233f273f50207feb8c7dd). Można go też odtworzyć poleceniami z sekcji "Model końcowy".

```powershell
python -m src.test_predict          # testy demonstratora (10 testów)
streamlit run app/demo.py           # interfejs w przeglądarce
python -m src.predict --t1 T1.tif --t2 T2.tif --out outputs\predict\demo1
python -m src.predict --t1 a.png --t2 b.png --gsd 0.5 --out outputs\predict\demo2
python -m src.predict --split test --out outputs\predict\test_check   # cały zbiór testowy z miarami
```

Dane wejściowe: para zobrazowań GeoTIFF tego samego obszaru w tym samym metrycznym układzie współrzędnych
(np. UTM, PUWG 1992). Analizowana jest część wspólna zasięgów, a rozdzielczość odczytywana z pliku.
Interfejs przyjmuje tylko GeoTIFF albo parę ze zbioru testowego LEVIR-CD+; plik TIFF bez układu współrzędnych
odrzuca. `src.predict` z wiersza poleceń przyjmuje też parę PNG/JPG/TIFF bez georeferencji o tym samym
rozmiarze. Rozdzielczość podaje się wtedy przez `--gsd`; bez tego obrazy są przetwarzane w oryginalnej skali,
z ostrzeżeniem i bez powierzchni w m2.

Przetwarzanie: T1 jest przepróbkowywany na siatkę T2 (Rasterio `reproject`, interpolacja dwuliniowa), oba obrazy
skalowane do 0,5 m filtrem Lanczosa, jeśli rozdzielczość różni się o więcej niż 10%. Mapa prawdopodobieństwa wraca
na siatkę T2 i dopiero tam jest progowana. Próg jest zapisany w pliku modelu; dla `runs/*/best.pt` czytany
z `eval_test/metrics.json`. Wynik: maska i nakładka PNG, statystyki JSON, lista obszarów CSV
(`--min-area` pomija małe obszary), a dla GeoTIFF także mapa zmian GeoTIFF z georeferencją T2.

W aplikacji można zmienić próg, minimalną powierzchnię obszaru oraz kolor, krycie i sposób zaznaczenia zmian.
Modele z `runs/` są dostępne w panelu "Zaawansowane". Dla par ze zbioru testowego LEVIR-CD+ pokazywana jest
też mapa błędów względem maski referencyjnej. Zakładka z mapą w terenie wymaga internetu (podkład OpenStreetMap).
Ustawienia serwera Streamlit są w `.streamlit/config.toml`.

Para przykładowa (Marrakesz 2015/2023, Maxar Open Data, CC BY-NC 4.0):

```powershell
python -m src.download_maxar --size 3072 --lonlat -7.919 31.608 `
  --t1-url https://maxar-opendata.s3.amazonaws.com/events/Morocco-Earthquake-Sept-2023/ard/29/120202010300/2015-01-08/1040010006B2B200-visual.tif `
  --t2-url https://maxar-opendata.s3.amazonaws.com/events/Morocco-Earthquake-Sept-2023/ard/29/120202010300/2023-03-28/1040010084646C00-visual.tif
python -m src.download_geoportal --xy 597850 442450 --years 2010 2025 --side 800   # ortofotomapy GUGiK (Borówno)
```

## Kolejność uruchamiania (część badawcza)

```powershell
python -m src.data_check            # kontrola zbioru i statystyki, kilka minut
python -m src.make_splits           # podział i norm_stats.json; deterministyczny (ziarno 42)
python -m src.check_loader
python -m src.test_models
python -m src.train --overfit 4 --epochs 60    # test przeuczenia na 4 obrazach
python -m src.train                 # uczenie według configs/train.yaml
python -m src.evaluate --run runs\<przebieg>
python -m src.evaluate --run runs\<przebieg> --swap                         # odwrócona kolejność (zanik)
python -m src.evaluate --run runs\<przebieg> --tta d4                       # 8 odbić/obrotów (E7)
python -m src.evaluate --run runs\<A> --ensemble runs\<B> runs\<C>          # zespół modeli (E7)
python -m src.summarize_runs        # outputs\results\runs_grouped.csv
python -m src.eval_resolution       # model końcowy na danych 0,6-2 m, ok. 3 min na GPU
```

## Model końcowy

Zespół trzech sieci `siam_r34_conc` uczonych z ziarnami 42, 1 i 2: fragmenty 512x512, 240 epok bez
wczesnego zatrzymania, losowa zamiana T1/T2 i silna augmentacja radiometryczna (eksperyment E6).
Wagi z epok 182, 210 i 165 (najwyższe F1 na walidacji w każdym przebiegu). Mapy prawdopodobieństwa
sieci są uśredniane, próg 0,345 dobrano na walidacji dla zespołu (eksperyment E7). Plik ma ok. 300 MB.

```powershell
python -m src.train --model siam_r34_conc --patch-size 512 --epochs 240 --patience 0 --swap-ab 0.5 --photometric strong --seed 42
# to samo z --seed 1 i --seed 2; niżej A = przebieg z ziarnem 2, B i C = pozostałe
python -m src.evaluate --run runs\<A> --ensemble runs\<B> runs\<C>
python -m src.evaluate --run runs\<A> --ensemble runs\<B> runs\<C> --swap
python -m src.export_model --run runs\<A> --ensemble runs\<B> runs\<C>   # models\model_koncowy.pt
```

## Dane

- 985 par: oficjalna część ucząca 637 (train_1-train_637), testowa 348 (train_638-train_985).
- Maski 1024x1024; w 32 maskach części uczącej jest łącznie 709 pikseli o wartościach 156 lub 254,
  dlatego zmianą jest piksel > 127.
- Udział pikseli zmian: train 4,65%, test 4,07%. Obrazy bez zmian: 65 w train, 14 w test.
- Walidacja: 94 obrazy (15% części uczącej) wylosowane z warstwowaniem według udziału zmian.
- Obrazy są fragmentami większych scen bez identyfikatora sceny, więc sąsiednie fragmenty mogą trafić
  do train i val. Zbiór walidacyjny służy tylko do porównań i doboru progu, wyniki podawane są na teście.
