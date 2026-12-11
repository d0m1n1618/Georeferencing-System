# Raport kontroli danych LEVIR-CD+

Wygenerowano: 2026-12-11 03:19  
Katalog danych: `LEVIR-CD+/LEVIR-CD+`  
Próg binaryzacji maski: piksel > 127 => zmiana

## Struktura

| Split | Pary | Maski puste | Śr. udział zmian | Mediana udziału | Globalny udział zmian | Obiekty |
|---|---|---|---|---|---|---|
| train | 637 | 65 (10.2%) | 4.65% | 2.86% | 4.65% | 31291 |
| test | 348 | 14 (4.0%) | 4.07% | 1.49% | 4.07% | 11099 |

## Kontrole

- Rozmiary masek: ['1024x1024'], tryby: ['L']
- Rozmiary obrazów A/B: ['1024x1024'], tryby: ['RGB']
- Pary o niezgodnym rozmiarze A/B/maska: 0
- Wartości występujące w maskach (łącznie): [0, 156, 254, 255]
- Maski z wartościami innymi niż 0/255: 32 plików, łącznie 709 pikseli (traktowane wg progu > 127).

| Split | Id | Wartości nietypowe (wartość: liczba pikseli) |
|---|---|---|
| train | train_39 | {"254": 35} |
| train | train_94 | {"156": 3} |
| train | train_97 | {"156": 2} |
| train | train_100 | {"156": 11} |
| train | train_101 | {"156": 18} |
| train | train_218 | {"254": 134} |
| train | train_263 | {"254": 41} |
| train | train_271 | {"156": 1} |
| train | train_272 | {"156": 1} |
| train | train_273 | {"156": 5} |
| train | train_275 | {"156": 2} |
| train | train_278 | {"156": 4} |
| train | train_279 | {"156": 1} |
| train | train_280 | {"156": 1} |
| train | train_282 | {"156": 1} |
| train | train_287 | {"156": 20} |
| train | train_288 | {"156": 48} |
| train | train_289 | {"156": 27} |
| train | train_291 | {"156": 7} |
| train | train_292 | {"156": 2} |
| train | train_293 | {"156": 3} |
| train | train_294 | {"156": 19} |
| train | train_295 | {"156": 2} |
| train | train_329 | {"254": 30} |
| train | train_363 | {"254": 45} |
| train | train_526 | {"254": 55} |
| train | train_528 | {"254": 68} |
| train | train_529 | {"254": 40} |
| train | train_531 | {"254": 73} |
| train | train_601 | {"156": 2} |
| train | train_603 | {"156": 7} |
| train | train_635 | {"254": 1} |

## Obiekty zmian (8-sąsiedztwo)

- Liczba obiektów: 42390; powierzchnia [m²]: P10 = 110.0, mediana = 217.2, P90 = 375.5
- train: dłuższy bok prostokąta opisującego obiekt > 256 px: 24, > 512 px: 1, maksimum 552 px
- test: dłuższy bok prostokąta opisującego obiekt > 256 px: 35, > 512 px: 9, maksimum 895 px
- Obiekty < 10 m² (≤ 40 px): 380 — mogą to być fragmenty budynków przy krawędzi kadru lub artefakty anotacji (do sprawdzenia wzrokowego); istotne przy analizie FP/FN.

## Nierównowaga klas (oficjalny train)

- Stosunek pikseli tła do zmian: 20.5 : 1 (punkt wyjścia dla `pos_weight` w BCE lub uzasadnienie Dice/Focal).

## Problemy strukturalne

- Brak (wszystkie trójki A/B/label kompletne, brak powtórzeń identyfikatorów).
