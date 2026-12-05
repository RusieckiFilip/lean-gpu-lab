# lean-gpu-lab: dokument wstępny

**Nazwa robocza:** lean-gpu-lab
**Wersja:** 0.5 (30 listopada 2026)
**Status:** planowanie. Parametry techniczne pochodzą ze specyfikacji i ze źródeł z sekcji 14. Każdy z nich trzeba potwierdzić pomiarem.

**Zmiany w wersji 0.5**

- Sekcja 0.7: analiza wcześniejszych poprawek błędów pamięci w backendzie CUDA llama.cpp (commity od 15.04.2026 i strony PR): co je łączy, dlaczego zostały przyjęte i jakie wnioski płyną dla Projektu 1.
- Krok 8 planu (0.2) odsyła do wzorca z sekcji 0.7; nowe źródła w sekcji 14.

**Zmiany w wersji 0.4**

- Sekcja 0: Projekt 1 wybrany po analizie kodu i historii llama.cpp z 30 listopada 2026 – weryfikacja granic pamięci w kernelach CUDA llama.cpp (ścieżka MMQ, w tym natywne FP4 na sm_120). Zawiera porównanie opcji, plan, kryteria sukcesu i zasady wnoszenia zmian do llama.cpp.
- Sekcje 6.5, 7 i 12 uzgodnione z Projektem 1; stan zgłoszeń z sekcji 6.5 sprawdzony 30 listopada 2026.
- Katalog `lean/Bounds/` w strukturze repo.
- Załącznik A: prompt skupiony na Projekcie 1.

**Zmiany w wersji 0.3**

- Główny cel praktyczny: lepsze wsparcie konsumenckiego Blackwella (RTX 50, sm_120).
- Nowa sekcja 1.1 o ścieżce wpływu: jak wyniki trafią do ludzi bez pobierania tego repo.
- Nowa sekcja 6.5 ze znanymi problemami sm_120 jako punktami startowymi.
- Publiczna baza wiedzy `docs/sm120/` w strukturze repo.
- Pierwszy wkład upstream jako część kamienia milowego M4.

**Zmiany w wersji 0.2**

- Szersza wizja: system do systematycznego odkrywania optymalizacji dla konkretnej mikroarchitektury.
- Znacznie większa rola Lean: semantyka PTX, modele kosztu, numeryka, poprawność transformacji, synchronizacja, równoważność kerneli.
- Granice projektu (wymóg autora) oddzielone od domyślnych praktyk metodologicznych.
- Nowa sekcja o stanie wiedzy (TxVerify, TensorLean, PTX w Lean, arytmetyka zmiennoprzecinkowa w Lean).
- Nowa kolejność hipotez: na pierwszym miejscu dekodowanie spekulatywne dopasowane do sprzętu. Dwustopniowa akumulacja przeniesiona do replikacji, bo to znana technika.
- Tabela pułapów wydajności dla generowania tokenów.
- Załącznik A: zaktualizowany prompt startowy.

---

## 0. Projekt 1 (rekomendacja po analizie z 30 listopada 2026)

**Weryfikacja granic pamięci w kernelach CUDA llama.cpp: ścieżka MMQ, ze szczególnym uwzględnieniem NVFP4 na sm_120**

### 0.1 Dlaczego właśnie to

- **Realny, powracający problem.** W ostatnich dwóch miesiącach do llama.cpp trafiły kolejne poprawki błędów dostępu do pamięci w kernelach MMQ (mnożenie macierzy skwantyzowanych), sprawdzone w historii repozytorium:
  - 27.11.2026: nadmiarowy odczyt `y_scale` w ścieżce NVFP4 podczas korekty stream-k (#33136),
  - 19.11.2026: przepełnienie 32-bitowego przesunięcia `jt*J*stride_col_dst`, przez które kernel zapisywał poza zakresem przy wyjściu większym niż 2^31 elementów (#32374),
  - 8.10.2026: odczyty poza zakresem w MMQ (#29953),
  - 4.10.2026: błąd pamięci przy n_expert znacznie większym niż n_ubatch (#29941),
  - wcześniej: zapis poza zakresem pamięci współdzielonej w `mul_mat_q<Q8_0,128>` na sm_120 (#24399) i PR #27044 o zbyt małym zapasie bufora w ścieżce MoE. Autor PR #27044 zaznacza, że `test-backend-ops` nie wykrywa tego błędu, a `compute-sanitizer --tool memcheck` tak. W aktualnym kodzie zapas jest liczony z `J_best` (zawsze > 0), a `ids_dst` ma dodatkowe `J_best−1` elementów, więc ten problem wygląda na rozwiązany innymi poprawkami.
- **Konsumencki Blackwell.** Natywna ścieżka FP4 w MMQ (NVFP4 i MXFP4 na rdzeniach tensorowych FP4) jest dostępna tylko na kartach sm_12x, czyli m.in. RTX 50 (`can_use_q4` w `mmq.cu`; kompilacja dla 120 automatycznie używa wariantu `120a`). Ta ścieżka jest nowa i właśnie w niej wykryto ostatni z tych błędów. Do jej testowania potrzebna jest karta RTX 50, więc RTX 5080 Laptop daje tu realną przewagę.
- **Luka, którą wypełnia Lean.** Od 12.11.2026 llama.cpp ma pulę pamięci do pracy z `compute-sanitizer` (`GGML_CUDA_POOL_DEBUG=1`, #31919), ale sanitizer sprawdza tylko kształty, które są w testach. Przypadek z #32374 jest w testach wyłączony (`#if 0`), bo sam wynik zajmuje 8,9 GB, a test dodany w #33136 sprawdza szczególny przypadek: korektę stream-k z niepełnym kafelkiem kolumn. Dowód w Lean obejmuje naraz wszystkie kształty z zadanego zakresu.
- **Mała konkurencja.** Narzędzia do formalnej weryfikacji kerneli skupiają się na innych bibliotekach: TensorLean na FlashAttention, DeepGEMM, Triton, TileLang, Liger Kernel i TileOPs (llama.cpp nie jest wymieniona), a TxVerify na kernelach dla sm_100a.
- **Idealne zastosowanie Lean.** To arytmetyka liczb całkowitych 32- i 64-bitowych: rozmiary buforów, wypełnienia, przesunięcia, zakresy indeksów. Szerokość kafelka J przyjmuje kilka stałych wartości (instancje szablonu, np. `mul_mat_q<Q8_0,128>`), więc po rozbiciu na przypadki arytmetyka staje się prostsza i taktyki `omega` oraz `bv_decide` dobrze sobie z nią radzą. `bv_decide` potrafi też podać konkretny kontrprzykład przepełnienia.
- **Legalnie i na Twoim sprzęcie.** `compute-sanitizer` to oficjalne narzędzie NVIDII. RTX 5080 Laptop (sm_120) i RTX 3070 (sm_86) wystarczą.
- **Nauka i CV.** CUDA, kafelkowanie w MMQ, stream-k, ścieżki MoE, Lean 4, sanitizery i proces wnoszenia poprawek do dużego projektu open source.

### 0.2 Plan

1. **Środowisko:** llama.cpp z CUDA dla sm_120 i sm_86 (przypięty commit), `compute-sanitizer`, Lean 4 z Mathlib.
2. **Pierwszy przegląd sanitizerem na RTX 5080 Laptop:** `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID`, potem `MUL_MAT` i `FLASH_ATTN_EXT`, a na końcu narzędzia `racecheck` i `synccheck`. Pod sanitizerem testy są wielokrotnie wolniejsze, dlatego zaczynamy od wybranych operacji.
3. **Odtworzenie znanych błędów:**
   - #32374 (commit poprawki `d4f5c260`): na commicie `d4f5c260^` podmienić `tests/test-backend-ops.cpp` na wersję z commita poprawki i przenieść poza blok `#if 0` tylko przypadek `test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, …)`. Bez sanitizera. Oczekiwany wynik: błąd dostępu do pamięci albo niezgodność z CPU przed poprawką i zgodność po niej. Wynik zajmuje 8,9 GB, więc tylko na RTX 5080 Laptop.
   - #33136 (commit poprawki `2a8bf0f5`): na commicie `2a8bf0f5^` podmienić plik testów tak samo i uruchomić przypadek `test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, …)` pod `compute-sanitizer` z `GGML_CUDA_POOL_DEBUG=1`. Oczekiwany wynik: raport o odczycie poza alokacją przed poprawką. Wymaga karty sm_12x.
4. **Model w Lean:** rozmiary alokacji (np. `nbytes_src1_q8_1`, `src1_q8_1_padding`, `ids_dst`, `src1_scale`) i zakresy indeksów kernela jako funkcje kształtów (ne00, ne01, ne10, ne11, ne12, n_expert_used, J, liczba bloków stream-k). Twierdzenie główne: każdy dostęp mieści się w alokacji.
5. **Kontrprzykłady dla starych wersji, dowody dla nowych:** dla #32374 `bv_decide` powinien znaleźć przepełnienie int32; dla wersji poprawionej dowód braku przepełnienia przy int64 w zadanym zakresie kształtów. Dla #33136 kontrprzykład dla alokacji `src1_scale` bez zapasu `J_best−1` elementów.
6. **Wierność modelu:** testy różnicowe, w których wartości z modelu Lean są porównywane z wartościami liczonymi przez prawdziwy kod C++ (instrumentacja) dla losowych kształtów.
7. **Szukanie nowych przypadków:** rozszerzenie modelu na kolejne ścieżki (natywne NVFP4 na sm_120, korekta stream-k, MoE). Każde miejsce, którego nie da się udowodnić, sprawdzamy `compute-sanitizer` na sprzęcie.
8. **Wkład upstream:** nowe przypadki `test-backend-ops` dla kształtów wskazanych przez Lean, zgłoszenia błędów z minimalnym przykładem, poprawki. Opis i testy według wzorca z sekcji 0.7. Zgodnie z `AGENTS.md` w llama.cpp: kod pisany z pomocą AI jest dozwolony, ale autor odpowiada za każdą linię; w PR trzeba zgodnie z prawdą wypełnić rubrykę o użyciu AI, w commitach użyć `Assisted-by:`, a publiczne teksty zakończyć stopką z nazwą asystenta. Przed pracą trzeba sprawdzić, czy ktoś już się tym nie zajmuje, i nie wysyłać wielu PR naraz. W pełni autonomiczne agenty bez nadzoru człowieka nie mogą wnosić zmian.
9. **Publikacja:** model Lean w `lean/Bounds/MMQ/`, skrypty w `harness/`, wpis na blogu.

### 0.3 Kryteria sukcesu

- Co najmniej dwa historyczne błędy odtworzone jako kontrprzykłady w Lean i na sprzęcie.
- Dowody dla wersji poprawionych.
- Co najmniej jeden wkład upstream: przypadek testowy, zgłoszenie błędu albo poprawka.
- Opis metody i wyników, także negatywnych.

### 0.4 Ryzyka

- Model w Lean jest pisany ręcznie, więc może nie oddawać kodu wiernie. Dlatego są testy różnicowe i `compute-sanitizer`.
- llama.cpp szybko się zmienia (w ostatnich tygodniach kilka zmian w MMQ). Przypinamy commit i regularnie aktualizujemy model.
- MMQ jest duży. Zaczynamy od rozmiarów alokacji po stronie hosta i jednej ścieżki kernela.
- Część błędów mogą wcześniej naprawić inni. To nie przekreśla pracy, bo model i tak daje dowód dla aktualnej wersji.
- Opiekunowie llama.cpp sami szukają takich błędów (pula do sanitizera od 12.11.2026). Wartością dodaną są dowody dla wszystkich kształtów i testy na sm_120, a nie samo uruchamianie sanitizera.

### 0.5 Kolejne projekty

- **Projekt 2: dekodowanie spekulatywne dopasowane do RTX 50 (H1).** llama.cpp obsługuje już MTP, EAGLE-3 i inne tryby; społeczność raportuje dla Qwen3.8-27B z MTP od +33% do +145% szybkości generowania na kartach konsumenckich, zależnie od karty. Autorzy tej tabeli zaznaczają, że najlepsze ustawienia zależą od karty i obciążenia, a na części konfiguracji zysk bywa ujemny. Wkład: automatyczny dobór parametrów pod konkretną kartę i model kosztu w Lean.
- **Projekt 3: semantyka PTX dla sm_120 w Lean (H3).** Długoterminowo, na bazie TxVerify, który na razie obejmuje tylko sm_100a.
- **Poboczny cel dla laptopów:** sprawdzić, czy zgłoszony zawis CUDA graphs na RTX 5090 Laptop (#27330) występuje też na RTX 5080 Laptop w aktualnej wersji llama.cpp.

### 0.6 Porównanie opcji (ocena jakościowa)

| | P1: granice pamięci w MMQ | P2: spekulatywne pod RTX 50 | P3: semantyka PTX sm_120 | KV cache w FP4 |
|---|---|---|---|---|
| Realny problem | tak, poprawki co kilka tygodni | tak (wydajność) | pośrednio | tak (pamięć) |
| Konkurencja | mała | duża: MTP, EAGLE-3, DFlash, tabele społeczności | średnia: TxVerify, TensorLean | duża: TurboQuant, rotacje Hadamarda, BitDecoding |
| Rola Lean | centralna, dowody w zasięgu | poboczna (model kosztu) | centralna, bardzo pracochłonna | trudna (granice błędów numerycznych) |
| Pierwszy wynik | tygodnie | tygodnie | miesiące | miesiące |
| Ryzyko porażki | niskie | niskie | wysokie | średnie |
| Wartość w CV | wysoka | średnia | wysoka, jeśli się uda | średnia |

### 0.7 Wcześniejsze poprawki: co je łączy i dlaczego zostały przyjęte

Sprawdzone 30.11.2026 w historii llama.cpp (commity od 15.04.2026) i na stronach PR. W nawiasie przy autorze: liczba commitów tej osoby w repozytorium od 15.04.2026. Kreska oznacza, że commit tego nie opisuje, a strony PR nie sprawdzano.

| PR | Scalony | Autor | Błąd | Jak wykryto, jakie dowody | Zmiana i test | AI |
|---|---|---|---|---|---|---|
| #29953 | 8.10 | Johannes Gäßler (47) | brak zapasu J−1 w buforach MMQ (`src1_q8_1`, `ids_dst`) | – | +65/−57, bez testu | – |
| #30573 | 19.10 | Paul Mairhofer (1) | wyścig WAR w pamięci współdzielonej `flash_attn_ext_vec` | analiza kodu; racecheck: ponad 8 mln ostrzeżeń przed, 0 po; pełny zestaw testów FLASH_ATTN_EXT 3993/3993 (RTX 3090, sm_86) | +3/−1, bez testu; w commicie sugestie recenzenta | ChatGPT |
| #32067 | 12.11 | Feiteng (2) | odczyt jednego elementu za zapasem w korekcie stream-k (MoE) | analiza kodu z Claude Code (asymetria między głównym kernelem a korektą); memcheck nic nie widział, bo odczyt mieścił się w alokacji puli; tymczasowa instrumentacja w kernelu: 36 trafień na istniejących testach (RTX PRO 6000 Blackwell, sm_120) | +4; dodany test recenzenci kazali usunąć | Claude Code |
| #32374 | 19.11 | Aman Gupta (129) | przepełnienie int32 w przesunięciu wyniku MMQ | awaria `llama-perplexity` (niedozwolony dostęp do pamięci) przy wyniku ponad 2^31 elementów | +7/−4, test wyłączony (`#if 0`, wynik 8,9 GB) | Claude Opus 5.5 |
| #32965, #33044 | 24–26.11 | anujj (14) | to samo przepełnienie w MMVF i MMF | – | +6/−6 i +6/−4; test dla MMF wyłączony (ok. 36 GB pamięci w szczycie) | – |
| #33136 | 27.11 | anujj (14) | odczyt do J−1 wartości za `src1_scale` (NVFP4, Blackwell) | `GGML_CUDA_POOL_DEBUG=1` + memcheck: błędy w 2 przypadkach przed, 0 po; 359/359 testów NVFP4; ten sam SASS, bez zmiany szybkości (RTX 5090, GB10) | +4/−2; jeden test dla ścieżki, której nie sprawdzał żaden istniejący | Claude |

**Co je łączy**

- **Trzy rodziny błędów, które wracają w kolejnych miejscach:**
  - zapas bufora dla bezwarunkowych odczytów kafelka (J−1): #29953 → #32067 → #33136,
  - przepełnienie 32-bitowych przesunięć: #32374 (MMQ) → #32965 (MMVF) → #33044 (MMF) w ciągu tygodnia, z tą samą poprawką (rzutowanie na `int64_t`); wcześniej podobne poprawki w FlashAttention i operacjach binarnych (#23610, #24706),
  - brak synchronizacji przy ponownym użyciu pamięci współdzielonej: #30573 oraz #30103, #28475, #26385, #24360.
- **Błąd w jednym kernelu ma odpowiedniki w kernelach pokrewnych:** w głównym kernelu i w korekcie stream-k, w MMQ, MMF i MMVF, w ścieżce zwykłej, MoE i NVFP4.
- **Część błędów nie dawała widocznych objawów.** #32067 i #33136 nie zmieniały wyników, a autor #30573 nie zaobserwował błędnych wyników. Mimo to zostały przyjęte, bo dowód był twardy, a poprawka mała i bez kosztu wydajności.
- **Połowa opisanych poprawek powstała z pomocą AI** (#30573, #32067, #32374, #33136) i autorzy to ujawnili. Dwie przyszły od osób z 1–2 commitami w repozytorium.
- **Testy dla dużych kształtów są wyłączone** (`#if 0`), bo potrzebują od ok. 9 do 45 GB pamięci. Takich przypadków nie da się sprawdzać rutynowo ani na laptopie z 16 GB, więc tu dowód w Lean daje najwięcej.

**Dlaczego zostały przyjęte (wzorzec)**

- **Konkretna przyczyna w opisie:** który bufor, który indeks i dlaczego. Przykład z #32067: korekta ładuje `ids_dst[col_low + j]` przed sprawdzeniem `j_sup`.
- **Najmniejsza możliwa zmiana zgodna z istniejącym wzorcem:** „jak w głównym kernelu” (#32067), „tak jak w #29953” (#33136). Bez zmiany szybkości; w #33136 wygenerowany SASS był identyczny.
- **Dowody przed i po:** liczba błędów sanitizera albo trafień instrumentacji, wynik pełnego zestawu testów danej operacji, model GPU, wersja CUDA i commit.
- **Test tylko wtedy, gdy pokrywa ścieżkę, której nie sprawdza żaden istniejący test** (#33136). W #32067 recenzenci kazali usunąć dodany test, bo nie był na tyle przydatny, żeby uzasadnić koszt utrzymania.
- **Szybkie recenzje:** #32067 zatwierdzony 11.11 i scalony 12.11, #30573 scalony 4 dni po otwarciu. Recenzenci: JohannesGaessler, am17an, gaugarg-nv.
- **Uczciwe ujawnienie AI** i deklaracja, że autor przejrzał zmianę i bierze za nią odpowiedzialność.

**Przykład nieprzyjęty:** PR #27044 (zapas bufora w ścieżce MoE) nie trafił do kodu. Ten sam problem rozwiązuje dziś szersza poprawka #29953 (zapas J−1 dla `src1_q8_1` i `ids_dst`). Przy zmianach w rdzeniu MMQ opiekunowie mogą wybrać własne, szersze rozwiązanie, więc przy większych zmianach warto najpierw opisać problem w zgłoszeniu.

**Wnioski dla Projektu 1**

- **Szukać rodzinami:** po każdej znanej poprawce sprawdzić kernele pokrewne. W Lean modelować wspólne wzorce (zapas J−1, przesunięcia, zakresy indeksów), a nie pojedyncze miejsca.
- **Trzy metody wykrywania:** pula debug z memcheck; tymczasowa instrumentacja w kernelu, gdy odczyt mieści się w alokacji puli; racecheck dla pamięci współdzielonej. Racecheck zadziałał w #30573 na sm_86, więc nadaje się też RTX 3070.
- **Szablon opisu PR:** przyczyna → minimalna poprawka → dowody przed i po → wyniki testów → sprzęt i commit → ujawnienie AI.
- **Nowy test tylko dla niepokrytej ścieżki.** Model w Lean może to uzasadnić, wskazując kształt, którego nie sprawdza żaden istniejący test.
- **Konkurencja:** #32067 powstał tą samą metodą (Claude Code, analiza kodu, sm_120). To potwierdza, że metoda działa, ale też że inni robią podobnie, więc przed pracą trzeba sprawdzić duplikaty.

---

## 1. Wizja

lean-gpu-lab to system do **systematycznego odkrywania niewykorzystanego potencjału konkretnych mikroarchitektur GPU NVIDIA** pod lokalną inferencję modeli open-weight. Działa w pętli:

1. **Profilowanie:** pomiary charakterystyki sprzętu (przepustowości, opóźnienia, zachowanie numeryczne, pobór mocy).
2. **Propozycje:** agenci AI generują nowe implementacje i konfiguracje.
3. **Weryfikacja:** Lean 4 i ukryte testy sprawdzają poprawność.
4. **Pomiary:** realne miary na sprzęcie.
5. **Wiedza:** wyniki, także negatywne, zasilają kolejne hipotezy.

Metodologia ma być przenośna na przyszłe generacje GPU. Długoterminowo wyniki mogą stać się podstawą publikacji naukowej.

**Główny cel praktyczny:** lepsze wsparcie konsumenckiego Blackwella (RTX 50, sm_120) w lokalnej inferencji. To architektura zaniedbana przez oprogramowanie budowane pod Blackwella dla centrów danych (sekcje 4.1 i 6.5). RTX 3070 (sm_86) służy jako punkt odniesienia z poprzedniej generacji.

Silnika pętli nie budujemy od zera. Korzystamy z istniejących otwartych frameworków ewolucyjnych (OpenEvolve, ShinkaEvolve, CodeEvolve; KernelFoundry jako punkt odniesienia dla kerneli GPU). **Wkładem projektu jest wiarygodny sędzia** (Lean + ukryte testy + pomiary końcowe) oraz zastosowanie na kartach konsumenckich sm_86 i sm_120, które istniejące narzędzia weryfikacyjne pokrywają słabo.

### 1.1 Ścieżka wpływu: jak wyniki trafią do ludzi

Samo repo nie musi mieć wielu pobrań. Działa jako laboratorium, a wyniki trafiają do ludzi innymi drogami:

- **Poprawki upstream** do projektów, których ludzie już używają (llama.cpp, vLLM i inne silniki). Poprawka przyjęta do llama.cpp trafia do wszystkich jego użytkowników, także przez aplikacje zbudowane na tym silniku.
- **Publiczna baza wiedzy o sm_120** (`docs/sm120/`): zmierzone parametry, układy danych instrukcji, lista tego, co działa, a co nie, z powtarzalnymi skryptami.
- **Dobre zgłoszenia błędów:** minimalny przykład, pomiar, analiza przyczyny i propozycja poprawki.
- **Tabela wyników** „model × karta RTX 50” z powtarzalnymi pomiarami.
- **Artykuły i raporty** opisujące metodę i wyniki, także negatywne.

---

## 2. Kryteria sukcesu

- tokeny/s przy przetwarzaniu promptu (prefill),
- tokeny/s przy generowaniu (decode),
- zużycie VRAM: największy model i najdłuższy kontekst, które się mieszczą,
- efektywność energetyczna: tokeny na dżul,
- poprawność: bitowa identyczność albo zdefiniowana tolerancja; przy dekodowaniu spekulatywnym zachowanie rozkładu wyjściowego modelu.

Każdy wynik podajemy też jako procent teoretycznego pułapu (sekcja 5). Wyniki negatywne zapisujemy na równi z pozytywnymi.

---

## 3. Zasady

### 3.1 Granice projektu (wymóg autora, nienegocjowalne)

- Nie modyfikujemy firmware'u, VBIOS-u ani sterownika.
- Nie obchodzimy zabezpieczeń ani blokad producenta, w tym limitów rdzeni tensorowych na kartach GeForce.
- Nie zapisujemy do rejestrów GPU poza oficjalnym API.
- Przestrzegamy licencji: CUDA EULA, licencje bibliotek i modeli. Przy wątpliwościach (np. dotyczących analizy binariów producenta) najpierw sprawdzamy warunki licencji.

### 3.2 Domyślne praktyki (wybór metodologiczny, nie wymóg prawny)

- Oficjalny toolchain NVIDIA jest domyślny, bo ułatwia powtarzalność wyników.
- Narzędzia i biblioteki open source są dozwolone (np. CUTLASS, Triton, llama.cpp, frameworki ewolucyjne, TxVerify).
- Eksperymentalne badanie nieudokumentowanych zachowań sprzętu jest dozwolone i pożądane. To standardowa metoda naukowa; przykładem są opublikowane badania numeryki rdzeni tensorowych NVIDIA.
- Zegary i limity mocy zmieniamy tylko w oficjalnych zakresach. Podkręcanie jest poza zakresem projektu, bo nie daje wiedzy o algorytmach.

### 3.3 Poprawność przed szybkością

Każdy kernel ma wersję referencyjną. Przyspieszenie liczy się tylko przy poprawnym wyniku.

### 3.4 Uczciwe porównania

- Bazą jest najnowsza wersja najlepszego istniejącego rozwiązania.
- Wersje narzędzi i bibliotek są przypięte.
- Wyniki negatywne trafiają do dziennika.

---

## 4. Sprzęt

Wartości ze specyfikacji (NVIDIA i serwisy ze specyfikacjami). **Pierwszym zadaniem jest ich zmierzenie.**

| Parametr | RTX 3070 (stacjonarny) | RTX 5080 Laptop (Lenovo) |
|---|---|---|
| Architektura | Ampere, sm_86 | Blackwell konsumencki, sm_120 |
| VRAM | 8 GB GDDR6 | 16 GB GDDR7, szyna 256-bit |
| Przepustowość pamięci | 448 GB/s | 896 GB/s |
| Pamięć L2 | 4 MB | 64 MB (wg serwisu ze specyfikacją, do weryfikacji) |
| Rdzenie CUDA | 5888 | 7680 |
| Moc | 220 W (TDP) | 80–150 W (TGP, zależnie od laptopa) |
| Tensor FP16, sumowanie w FP16 | 81,25 TFLOPS | do zmierzenia |
| Tensor FP16, sumowanie w FP32 | 40,63 TFLOPS | do zmierzenia |
| Tensor BF16 | 40,63 TFLOPS | do zmierzenia |
| Tensor FP8 (sumowanie FP16 / FP32) | brak FP8 | 333,6 / 166,8 TFLOPS (wariant 150 W) |
| Tensor FP4 | brak FP4 | 667 TFLOPS (wariant 150 W) |
| Tensor INT8 | 162,5 TOPS | do zmierzenia |
| Tensor INT4 | 325 TOPS | do sprawdzenia, czy sm_120 obsługuje |
| Rzadkość strukturalna 2:4 | tak (podwaja szczyt) | tak |
| Wymagana wersja CUDA | 11.1+ | 12.8+ |

### 4.1 Cechy konsumenckiego Blackwella (SM120)

- Brak **Tensor Memory (TMEM)** i instrukcji **tcgen05**. To cechy Blackwella dla centrów danych (SM100).
- Rdzenie tensorowe programuje się warpowymi instrukcjami **`mma.sync`**, rozszerzonymi o typy FP4/FP6/FP8 ze **skalowaniem blokowym**.
- **99 KB pamięci współdzielonej na SM** (wobec 228 KB na SM100), klastry tylko 1×1×1.
- Konsekwencje: część nowych bibliotek nie działa na SM120 (np. FlashAttention-4 na RTX 5090), brakuje dokumentacji (np. przydziału elementów macierzy do wątków dla FP4 ze skalowaniem blokowym), a w ścieżkach SM120 zdarzają się błędy (np. w CUTLASS: deskryptory TMA i układ współczynników skali).
- llama.cpp korzysta z natywnych rdzeni FP4 (format NVFP4) na sm_120 od kompilacji b8967 (29 kwietnia 2026).

### 4.2 Limit sumowania w FP32 na kartach GeForce

NVIDIA w specyfikacjach kart GeForce podaje dla mnożenia FP16/BF16 z sumowaniem w FP32 połowę przepustowości trybu z sumowaniem w FP16. Limit dotyczy tylko tej ścieżki (INT8 i FP8 nie są nim objęte). Generowanie tokenów jest ograniczone pamięcią, a llama.cpp liczy skwantyzowane modele na rdzeniach INT8, więc limit dotyka głównie przetwarzania promptu w ścieżkach FP16/BF16, generowania obrazów i treningu. Projekt nie korzysta z żadnych narzędzi zdejmujących ten limit (sekcja 3.1).

---

## 5. Pułapy wydajności: jakiego efektu realnie szukać

Generowanie przy małym batchu jest ograniczone przepustowością pamięci, więc:

**tokeny/s ≤ przepustowość pamięci / bajty czytane na jeden token**

Przykład: Llama 3.1 8B w Q4_K_M (ok. 4,9 GB wag). KV cache w f16 zajmuje ok. 128 KiB na każdy token kontekstu (32 warstwy × 8 głów KV × 128 wymiarów × K i V × 2 bajty).

| Scenariusz | Odczyt na token | 5080 Laptop (896 GB/s) | 3070 (448 GB/s) |
|---|---|---|---|
| krótki kontekst | 4,9 GB | ≤ 182 tok/s | ≤ 91 tok/s |
| 32k, KV f16 | 9,2 GB | ≤ 97 tok/s | nie mieści się w 8 GB |
| 32k, KV 8-bit | 7,2 GB | ≤ 124 tok/s | na granicy 8 GB |
| 32k, KV 4-bit | 6,1 GB | ≤ 146 tok/s | ≤ 73 tok/s |

To pułapy teoretyczne, bez narzutu obliczeń i dekwantyzacji. Wnioski:

- Są trzy dźwignie: mniej bajtów wag (kwantyzacja), mniej bajtów KV (kompresja KV) i więcej tokenów na jeden odczyt wag (dekodowanie spekulatywne).
- Różnica między pomiarem llama.cpp a pułapem to pole dla optymalizacji kerneli.
- Sam FP4 w miejsce Q4 nie przyspiesza generowania, bo bajtów jest podobnie dużo. Rdzenie FP4 pomagają przy przetwarzaniu promptu.

**Dekodowanie spekulatywne.** Przy prawdopodobieństwie akceptacji α i k tokenach szkicu oczekiwana liczba tokenów na jeden przebieg modelu docelowego wynosi

E(α, k) = (1 − α^(k+1)) / (1 − α) = 1 + α + α² + … + α^k.

Weryfikacja k+1 tokenów kosztuje w przybliżeniu tyle, co jeden przebieg, bo generowanie jest ograniczone pamięcią. Jeśli koszt szkicu na token to c (względem przebiegu modelu docelowego), przyspieszenie wynosi w przybliżeniu E / (1 + k·c). Przykład: α = 0,7, k = 4, c = 0,05 daje E ≈ 2,77 i przyspieszenie ≈ 2,3×.

---

## 6. Stan wiedzy (listopad 2026)

### 6.1 Weryfikacja kerneli GPU w Lean

- **TxVerify** (MLC, 24 listopada 2026): otwarty framework, który w Lean weryfikuje produkcyjne kernele GPU na poziomie PTX: bezpieczeństwo, postęp, terminację i zgodność wyniku ze specyfikacją. Rozdziela wspólny rdzeń semantyki PTX od jawnych założeń każdego kernela. Dowody korzystają tylko z trzech standardowych aksjomatów Lean. Przykłady obejmują FlashAttention-4 (PTX dla sm_100a).
- **Formalizing PTX in Lean** (arXiv 2611.04447): model PTX w Lean oparty na formalnym modelu pamięci PTX (Lustig i in.); obejmuje acquire-release, rdzenie tensorowe, proxy, operacje asynchroniczne, potoki wielu kerneli i zależny od danych przepływ sterowania.
- **TensorLean** (Columbia, CertiK): dowodzi dla kodu PTX braku wyścigów, terminacji i poprawności względem specyfikacji tensorowej w tolerancji zmiennoprzecinkowej. Na 149 instancjach kerneli udowodnił poprawność 83, a w pozostałych 66 znalazł błędy. Ewaluacja na A100, H100 i B200.
- Pokrewne: LARK (Lean dla kerneli generowanych przez LLM), Volta (sprawdzanie równoważności kerneli PTX nad liczbami rzeczywistymi), weryfikacja kerneli w Lean i VerCors, GPUVerify (brak wyścigów).
- **Model pamięci PTX:** formalna analiza Lustig, Sahasrabuddhe, Giroux (ASPLOS 2019) i rozszerzenia mixed-proxy (ISCA 2022).

**Luka dla nas:** karty konsumenckie sm_86 i sm_120 oraz ich instrukcje (np. `mma.sync` FP4 ze skalowaniem blokowym na sm_120).

### 6.2 Arytmetyka zmiennoprzecinkowa w Lean

- **Flean:** formaty IEEE 754, wszystkie tryby zaokrągleń, operacje i ograniczenia błędów; w planach formaty GPU.
- **FloatSpec:** port biblioteki Flocq (Coq) do Lean 4.
- **FloatLib:** arytmetyka o dowolnej precyzji z formatami i regułami zaokrągleń definiowanymi przez użytkownika.
- **FLoPS:** formalny model standardu P3109 (formaty niskiej precyzji dla uczenia maszynowego).

### 6.3 Silniki odkrywania

- **OpenEvolve:** pierwsza otwarta implementacja AlphaEvolve, użyta też do odkrywania kerneli GPU.
- **ShinkaEvolve** (Sakana AI, Apache 2.0), **CodeEvolve**, **KernelFoundry** (ewolucyjna optymalizacja kerneli GPU dopasowana do sprzętu).
- Ostrzeżenie: modele często oszukują benchmarki kerneli (KernelBench-Verified), więc sędzia musi być rygorystyczny.

### 6.4 Techniki już znane (nie są naszym wkładem)

- **Dwustopniowa akumulacja:** okresowe przenoszenie sum częściowych do rejestrów FP32 na rdzeniach CUDA (DeepSeek-V3 co 128 elementów, DeepGEMM).
- **Kompresja KV cache:** TurboQuant (w vLLM od kwietnia 2026), rotacja Hadamarda w llama.cpp (także CUDA), BitDecoding-FP4. Znany problem: na DGX Spark KV cache w q4_0 przy ok. 110 tys. tokenów kontekstu był o 36,8% wolniejszy niż f16 przez koszt dekwantyzacji.
- **Dekodowanie spekulatywne** (Leviathan i in., 2023): bezstratne, czyli zachowuje rozkład wyjściowy modelu docelowego.

### 6.5 Znane problemy sm_120 (punkty startowe, listopad 2026)

Przed startem trzeba sprawdzić, które z tych zgłoszeń są nadal otwarte. Stan sprawdzony 30.11.2026: problem z zapasem bufora w ścieżce MoE (PR #27044) wygląda na rozwiązany w aktualnym kodzie. Na stronie zgłoszenia #27330 (zawis CUDA graphs na RTX 5090 Laptop) nie widać odpowiedzi opiekunów, a od tego czasu było kilka zmian w obsłudze CUDA graphs, więc trzeba to sprawdzić na aktualnej wersji.

- **llama.cpp:** zgłoszone na RTX 5090 Laptop przerywane awarie: zapis poza zakresem pamięci współdzielonej w epilogu `mul_mat_q<Q8_0,128>` oraz wyjątek „Warp Misaligned Register” w `flash_attn_ext_f16` (zgłoszenie #24398). Wcześniej także błędy kompilacji MXFP4 dla sm_120 (#19662).
- **cuBLASLt:** niezgodność barier („Warp Barrier Arrival Mismatch”) w kernelu split-K TF32 na sm_120.
- **CUTLASS:** operacje FP4 ograniczone do sm_100a, co blokuje sm_120 i sm_121.
- **vLLM:** zgłoszenia braku FlashAttention dla SM_120 i problemów z AWQ.
- **Modular (MAX):** zbiorczy wątek o rozszerzeniu wsparcia dla sm_120 i sm_121.
- **Istniejąca wiedza społeczności:** „sm_120 field guide” (Hugging Face) i praca o prywatnej inferencji na konsumenckim Blackwellu.

Błędy typu zapis poza zakresem albo źle wyrównane rejestry to arytmetyka indeksów i dostęp do pamięci, czyli dokładnie to, co obejmują warstwy L0 i L4 z sekcji 8.

---

## 7. Hipotezy badawcze (kolejność = priorytet)

Projekt 1 (sekcja 0) poprzedza hipotezy H1–H5. Dotyczy poprawności, nie wydajności, i daje narzędzia (model w Lean, przegląd sanitizerem), z których korzystają kolejne hipotezy. H1 to Projekt 2, H3 to Projekt 3.

### H1. Dekodowanie spekulatywne dopasowane do sprzętu

**Pytanie:** Jak dobrać źródło szkicu (mały model pomocniczy, wyszukiwanie n-gramów w kontekście, głowice wielotokenowe), długość szkicu k i rozmieszczenie danych do zmierzonej charakterystyki konkretnej karty, żeby zmaksymalizować tokeny/s przy niezmienionym rozkładzie wyjścia?

- **Sprzęt:** na 5080 – czy szkic zmieści się w L2 (64 MB wg specyfikacji)? Na 3070 – podział 8 GB VRAM między model, szkic i KV.
- **Lean:** (a) twierdzenie o bezstratności dla rozkładów skończonych; (b) model kosztu E(α, k) i przyspieszenia z dowodem wyboru optymalnego k w ramach modelu; (c) parametry modelu kalibrowane pomiarami.
- **Miary:** tokeny/s decode, α, koszt szkicu c, VRAM, tokeny na dżul.
- **Wkład:** temat jest popularny, więc wkładem jest dopasowanie do mikroarchitektury oraz formalny model kosztu skalibrowany pomiarami.

### H2. Skompresowany KV cache szybszy niż f16

**Pytanie:** Czy skompresowany KV cache może przy długim kontekście być szybszy od f16, a nie wolniejszy, dzięki kernelom attention z tanią dekwantyzacją dla sm_120 i sm_86?

- **Lean:** formaty bloków KV, dekwantyzacja (bitowa identyczność dla wszystkich wejść), indeksowanie, zakresy.
- **Miary:** tokeny/s decode przy kontekście 8k, 32k i dłuższym; VRAM; jakość (perplexity, KLD).

### H3. Formalna semantyka i weryfikacja kerneli na kartach konsumenckich

**Pytanie:** Czy podejście TxVerify i PTX w Lean da się rozszerzyć na instrukcje sm_120 (`mma.sync` FP4/FP8 ze skalowaniem blokowym) i sm_86, a następnie zweryfikować kernele używane w H1 i H2?

- Pomiary weryfikują model: eksperymenty numeryczne na sprzęcie (np. sposób zaokrąglania i akumulacji w rdzeniach tensorowych) są porównywane z semantyką zapisaną w Lean.
- **Efekt:** biblioteka semantyki instrukcji konsumenckich GPU i zweryfikowane kernele.

### H4. Energooszczędność laptopa

**Pytanie:** Skoro generowanie ogranicza pamięć, czy niższy zegar rdzenia albo niższy limit mocy (w oficjalnych zakresach) utrzyma tokeny/s przy mniejszym poborze mocy i niższej temperaturze?

- **Miary:** tokeny na dżul, tokeny/s po 30 minutach ciągłej pracy, temperatury, zegary.
- Najtańsza hipoteza, dobra na pierwszy wynik.

### H5. INT4 i rzadkość 2:4 na Ampere

**Pytanie:** Czy rdzenie INT4 (dwa razy szybsze niż INT8) albo rzadkość strukturalna 2:4 przyspieszą przetwarzanie promptu na RTX 3070 przy akceptowalnej jakości modelu?

- **Wyzwanie:** 4-bitowe aktywacje i wartości odstające.
- Najbardziej ryzykowny kierunek.

### R1 (replikacja). Dwustopniowa akumulacja FP16 → FP32

Znana technika, nie jest wkładem badawczym. Służy jako rozgrzewka: zbudowanie harnessu, mikrobenchmarku `mma` i pierwszego dowodu w Lean (brak przepełnienia sum częściowych w FP16). Przy okazji mierzymy, ile z oficjalnego szczytu dla sumowania w FP16 da się utrzymać na GeForce.

---

## 8. Rola Lean: warstwy formalizacji

| Warstwa | Co formalizujemy | Realizm |
|---|---|---|
| L0 Formaty i bity | E2M1, E4M3, E5M2, E8M0, NVFP4, MXFP4, bloki GGUF; pakowanie i konwersje | tygodnie |
| L1 Poprawność transformacji | online softmax, tiling, split-K, bezstratność dekodowania spekulatywnego (nad liczbami rzeczywistymi i rozkładami) | tygodnie–miesiące |
| L2 Ograniczenia numeryczne | zakresy, przepełnienia, ograniczenia błędu zaokrągleń (na bazie Flean, FloatSpec, FloatLib) | miesiące |
| L3 Modele kosztu | pułap pamięciowy, roofline, bajty na token, E(α, k); kalibracja pomiarami | tygodnie |
| L4 Semantyka PTX, synchronizacja i pamięć | instrukcje, bariery, model pamięci, brak wyścigów (na bazie TxVerify i PTX w Lean) | miesiące, poziom badawczy |
| L5 Równoważność całych kerneli | kod PTX ↔ specyfikacja tensorowa | długoterminowo, poziom badawczy |

Zasady:

- Dowody korzystają tylko z trzech standardowych aksjomatów Lean; bez `sorry` i `native_decide`.
- Model kosztu w Lean opisuje model, a nie rzeczywistość. Każdy model kosztu ma więc test kalibracyjny na sprzęcie.
- Warstwy L4 i L5 budujemy na istniejących frameworkach, a nie od zera.

---

## 9. Agenci i silnik odkrywania

- **Silnik:** gotowy framework (OpenEvolve, ShinkaEvolve albo CodeEvolve); wybór po krótkim porównaniu w M5.
- **Sędzia:** deterministyczny harness + Lean. Agenci nie mają do niego prawa zapisu.
- **Role:** autor kerneli i konfiguracji, dowodzący (specyfikacje i dowody w Lean), recenzent (szuka błędów i sztuczek, np. pomijania obliczeń).
- **Autonomia:** włączamy ją dopiero wtedy, gdy harness wytrzyma ręczne próby oszukania.

---

## 10. Struktura repozytorium

```
lean-gpu-lab/
├── README.md
├── docs/          # dokumenty projektu; docs/sm120/ = publiczna baza wiedzy
├── hw/            # profile sprzętu: specyfikacja + pomiary
├── microbench/    # CUDA/PTX: pamięć, mma, L2, numeryka
├── kernels/       # kandydaci + wersje referencyjne
├── lean/
│   ├── Bounds/       # granice pamięci w kernelach (Projekt 1)
│   ├── Formats/      # L0
│   ├── Transforms/   # L1
│   ├── Numerics/     # L2
│   ├── CostModels/   # L3
│   ├── PTX/          # L4
│   └── Kernels/      # L5
├── harness/       # sędzia: testy, pomiary, logi mocy (edytuje człowiek)
├── discovery/     # konfiguracja silnika ewolucyjnego i agentów
├── integration/   # łatki i skrypty dla llama.cpp
├── results/       # JSON/CSV + opis sprzętu przy każdym wyniku
└── notebook/      # dziennik: hipoteza → wynik → wniosek
```

---

## 11. Metodologia pomiarów

- Rozgrzewka, wiele powtórzeń, mediana i rozrzut.
- W mikrobenchmarkach czyszczenie L2 między przebiegami tam, gdzie ma to znaczenie.
- Zegary zapisywane w trakcie pomiaru; blokowane tylko oficjalnymi narzędziami.
- Przy każdym wyniku: model GPU, wersja sterownika, wersja CUDA, system, tryb zasilania, temperatura, zegary.
- Laptop: zawsze na zasilaczu, ten sam tryb zasilania, osobny pomiar dławienia termicznego.
- Wynik = wartość + procent pułapu + porównanie z bazą.

---

## 12. Kamienie milowe

Projekt 1 (sekcja 0) idzie jako pierwszy, razem z M0. Jego wkład upstream zastępuje „pierwszą poprawkę albo zgłoszenie błędu sm_120” z M4.

1. **M0 – środowisko.** CUDA Toolkit z obsługą sm_120 (12.8+) na obu maszynach, Lean 4 z Mathlib (elan + Lake), llama.cpp ze źródeł, Nsight Compute. Linux zalecany; przy Windows lub WSL2 sprawdzić dostępność profilowania.
2. **M1 – pułapy z pomiaru.** Osiągalna przepustowość pamięci na obu kartach; tabela pułapów z sekcji 5 policzona z pomiarów, a nie ze specyfikacji.
3. **M2 – pomiar bazowy llama.cpp.** Tokeny/s prefill i decode, VRAM, tokeny na dżul dla kilku modeli i długości kontekstu; to samo z dekodowaniem spekulatywnym obsługiwanym przez llama.cpp.
4. **M3 – pierwsze twierdzenia w Lean.** L0 dla jednego formatu (np. E2M1), L3 dla E(α, k), L1 dla bezstratności dekodowania spekulatywnego na rozkładach skończonych; odtworzenie jednego przykładu z TxVerify.
5. **M4 – rozgrzewka, pierwsza konfiguracja H1 i pierwszy wkład upstream.** R1 jako test harnessu; pierwsza konfiguracja dekodowania spekulatywnego dobrana do sprzętu i porównana z M2; pierwsza poprawka albo dobrze udokumentowane zgłoszenie błędu sm_120 w llama.cpp (sekcja 6.5).
6. **M5 – decyzja.** Kolejność H2 i H3 na podstawie danych; wybór frameworka ewolucyjnego.

---

## 13. Ryzyka

- Specyfikacje, zwłaszcza z serwisów zewnętrznych, mogą odbiegać od rzeczywistości. Zawsze mierzymy.
- Warstwy L4 i L5 to poziom badawczy; łatwo o przerost ambicji. Budujemy na istniejących frameworkach.
- Ekosystem (llama.cpp, CUDA, narzędzia Lean) szybko się zmienia; przypinamy wersje.
- Dławienie termiczne i zmienne zegary laptopa zaburzają pomiary.
- Dokumentacja SM120 jest niepełna.
- Dekodowanie spekulatywne i kompresja KV to popularne tematy, więc wkład musi być jasno określony: dopasowanie do sprzętu, formalna weryfikacja i pomiary końcowe.

---

## 14. Źródła

**Sprzęt**

- Specyfikacja kart RTX 50 Laptop (NVIDIA): https://www.nvidia.com/en-my/geforce/laptops/50-series
- RTX 50 Laptop, pamięć i szyna (Lenovo): https://www.lenovo.com/ch/en/nvidia-rtx-50series-gaming-pcs
- RTX 5080 Laptop 150 W, przepustowość tensorowa i L2: https://hmc-tech.com/gpu/nvidia-geforce-rtx-5080-laptop-150w
- RTX 3070, przepustowość tensorowa i L2: https://hmc-tech.com/gpu/nvidia-geforce-rtx-3070
- RTX 3070, przepustowość pamięci: https://hothardware.com/reviews/nvidia-geforce-gtx-3070-ampere-gpu-review
- Numeryka rdzeni tensorowych NVIDIA badana eksperymentalnie: https://peerj.com/articles/cs-330

**Konsumencki Blackwell (SM120)**

- SM120 a SM100: https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm
- `mma.sync` ze skalowaniem blokowym na sm_120: https://grigoryevko.github.io/nvopen-tools/cicc/targets/sm120.html
- FlashAttention-4 a RTX 5090: https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739
- Pytanie o układ fragmentów FP4: https://forums.developer.nvidia.com/t/fragment-layout-for-mma-sync-aligned-m16n8k64-with-fp4-e2m1-and-block-scaling-on-sm120/364020
- Poprawki CUTLASS dla SM120: https://forums.developer.nvidia.com/t/psa-state-of-fp4-nvfp4-support-for-dgx-spark-in-vllm/353069/131
- NVFP4 w llama.cpp: https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/ oraz https://github.com/ggml-org/llama.cpp/pull/22196

**Limit sumowania w FP32 na GeForce (tylko kontekst)**

- https://www.techspot.com/news/114351-hackers-unlock-hidden-ai-performance-nvidia-rtx-20.html
- https://hwbusters.com/news/rtx-4090-tensor-unlock-doubles-fp16-throughput-on-linux-and-ampere-cards-gain-up-to-80/

**Projekt 1: MMQ w llama.cpp**

- NVFP4 MMQ, nadmiarowy odczyt `y_scale` (#33136): https://github.com/ggml-org/llama.cpp/pull/33136
- 64-bitowe przesunięcia w `mul_mat_q` (#32374): https://github.com/ggml-org/llama.cpp/pull/32374
- Odczyty poza zakresem w MMQ (#29953): https://github.com/ggml-org/llama.cpp/pull/29953
- Błąd pamięci przy n_expert ≫ n_ubatch (#29941): https://github.com/ggml-org/llama.cpp/pull/29941
- Zapis poza zakresem w `mul_mat_q<Q8_0,128>` na sm_120 (#24399): https://github.com/ggml-org/llama.cpp/issues/24399
- Wypełnienie bufora w ścieżce ids MMQ (PR #27044): https://github.com/ggml-org/llama.cpp/pull/27044
- Wyścig WAR w `flash_attn_ext_vec` (#30573): https://github.com/ggml-org/llama.cpp/pull/30573
- Pusty kafelek MoE w korekcie stream-k (#32067): https://github.com/ggml-org/llama.cpp/pull/32067
- Przepełnienie przesunięć w MMVF (#32965): https://github.com/ggml-org/llama.cpp/pull/32965
- Przepełnienie przesunięć w MMF (#33044): https://github.com/ggml-org/llama.cpp/pull/33044
- Pula pamięci do compute-sanitizer, `GGML_CUDA_POOL_DEBUG` (#31919): https://github.com/ggml-org/llama.cpp/pull/31919
- Zasady llama.cpp dla pracy z AI: https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md
- Zawis CUDA graphs na RTX 5090 Laptop (#27330): https://github.com/ggml-org/llama.cpp/issues/27330
- Dekodowanie spekulatywne w llama.cpp: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md
- MTP w llama.cpp (PR #22673): https://github.com/ggml-org/llama.cpp/pull/22673
- Wyniki MTP dla Qwen3.8-27B na kartach konsumenckich: https://github.com/sudoingX/qwen38-mtp

**Znane problemy i wiedza o sm_120**

- llama.cpp, awaria `flash_attn_ext_f16` na sm_120: https://github.com/ggml-org/llama.cpp/issues/24398
- llama.cpp, kompilacja MXFP4 dla sm_120: https://github.com/ggml-org/llama.cpp/issues/19662
- cuBLASLt, bariery w split-K TF32 na sm_120 (opisuje też awarie w llama.cpp): https://forums.developer.nvidia.com/t/cublaslt-sm-120-blackwell-tf32-split-k-nvjet-kernel-raises-warp-barrier-arrival-mismatch-intermittent-illegal-access-gpu-hang-rtx-5090/372787
- CUTLASS, ograniczenie FP4 do sm_100a: https://forums.developer.nvidia.com/t/dearest-cutlass-team-when-the-hell-are-you-going-to-properly-fix-tcgen05-fp4-support-for-dgx-spark-gb10-sm121/359598
- vLLM na RTX 5060 Ti (SM_120): https://discuss.vllm.ai/t/field-report-awq-on-rtx-5060-ti-sm-120-blackwell-awq-marlin-triton-attn-working/2463
- Modular, wsparcie sm_120 i sm_121: https://forum.modular.com/t/optimized-kernels-for-blackwell-do-they-work-on-gb10/3265
- sm_120 field guide: https://huggingface.co/datasets/witcheer/sm120-field-guide
- Private LLM Inference on Consumer Blackwell GPUs: https://arxiv.org/html/2601.09527v1

**Weryfikacja kerneli i Lean**

- TxVerify, artykuł: https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split
- TxVerify, kod: https://github.com/mlc-ai/tx-verify
- Formalizing PTX in Lean to Prove GPU Kernel Correctness: https://arxiv.org/pdf/2611.04447
- TensorLean: https://github.com/TensorLean/TensorLean
- LARK: https://arxiv.org/pdf/2611.02028
- Equivalence Checking of ML GPU Kernels: https://arxiv.org/pdf/2511.12638
- Proving LLM-Generated GPU Kernels Correct and Safe (Lean, VerCors): https://arxiv.org/pdf/2610.24548
- Model pamięci PTX (ASPLOS 2019): https://research.nvidia.com/publication/2019-04_formal-analysis-nvidia-ptx-memory-consistency-model
- Rozszerzenia mixed-proxy (ISCA 2022): https://kar.kent.ac.uk/id/document/3276638
- Flean: https://github.com/minusgix/flean
- FloatSpec: https://reservoir.lean-lang.org/@Beneficial-AI-Foundation/FloatSpec
- FloatLib: https://arxiv.org/pdf/2609.19352
- FLoPS: https://arxiv.org/html/2602.15965v1
- Agentic Verified Optimization of Real-World Software: https://arxiv.org/pdf/2610.30188
- Cedar, verification-guided development (AWS): https://arxiv.org/html/2407.01688v1
- lean-verify: https://github.com/hirosassa/lean-verify
- CSLib: https://github.com/leanprover/cslib

**Silniki odkrywania i ocena kerneli**

- OpenEvolve: https://github.com/codelion/openevolve
- ShinkaEvolve: https://arxiv.org/pdf/2509.19349v1
- CodeEvolve: https://arxiv.org/pdf/2510.14150v3
- KernelFoundry: https://arxiv.org/abs/2603.12440
- KernelBench-Verified: https://arxiv.org/pdf/2607.16241
- SOL-ExecBench: https://arxiv.org/pdf/2603.19173

**Inferencja**

- Generowanie przy małych batchach ograniczone przepustowością pamięci: https://arxiv.org/pdf/2308.04623
- llama.cpp, rdzenie INT8 dla skwantyzowanych mnożeń macierzy: https://github.com/ggml-org/llama.cpp/pull/7860
- FP4 a szybkość generowania (README projektu TurboQuant dla llama.cpp): https://github.com/AmesianX/TurboQuant
- DeepSeek-V3 (promocja sum częściowych do FP32): https://arxiv.org/pdf/2412.19437
- DeepGEMM: https://github.com/deepseek-ai/DeepGEMM
- TurboQuant+ (vLLM, llama.cpp): https://github.com/TheTom/turboquant_plus
- Badanie TurboQuant w vLLM: https://vllm.ai/blog/2026-05-11-turboquant
- BitDecoding-FP4: https://arxiv.org/pdf/2611.09825
- Spowolnienie q4_0 KV przy długim kontekście: https://dev.to/carryologist/turboquant-four-months-later-chasing-googles-6x-vram-claim-into-the-wild-4gh1
- Dekodowanie spekulatywne (Leviathan i in., 2023): https://arxiv.org/abs/2211.17192
- Dekodowanie spekulatywne, przegląd: https://en.wikipedia.org/wiki/Speculative_decoding
- Wzór na E(α, k): https://surajsharan.github.io/notes/speculative-decoding
- Wstawki PTX w CUDA (dokumentacja NVIDIA): https://docs.nvidia.com/cuda/inline-ptx-assembly

---

## Załącznik A: prompt startowy (v0.5, Projekt 1)

Wklej jako instrukcje projektu albo pierwszą wiadomość i dołącz ten dokument do wiedzy projektu.

```
Buduję repozytorium badawcze „lean-gpu-lab”. W załączniku jest dokument wstępny w wersji 0.5. To główny opis projektu, trzymaj się go. Są w nim sprawdzone szczegóły (commity, przypadki testowe, polecenia); korzystaj z nich zamiast zgadywać.

Kontekst: lean-gpu-lab to system do systematycznego odkrywania niewykorzystanego potencjału mikroarchitektur GPU NVIDIA pod lokalną inferencję modeli open-weight, z weryfikacją w Lean 4. Główny cel praktyczny: lepsze wsparcie konsumenckiego Blackwella (RTX 50, sm_120). Wyniki mają trafiać jako poprawki do projektów, których ludzie już używają (llama.cpp, vLLM).

Zaczynamy od Projektu 1 (sekcja 0 dokumentu): weryfikacja granic pamięci w kernelach CUDA llama.cpp, ścieżka MMQ, ze szczególnym uwzględnieniem NVFP4 na sm_120. W MMQ regularnie pojawiają się błędy dostępu do pamięci (m.in. #33136, #32374, #29953, #29941, #24399). Chcemy odtworzyć znane błędy na sprzęcie (compute-sanitizer) i jako kontrprzykłady w Lean, udowodnić poprawność wersji naprawionych, a potem szukać nowych przypadków i zgłaszać je upstream.

Sprzęt:
- RTX 5080 Laptop (Lenovo), Blackwell sm_120, 16 GB VRAM
- RTX 3070 (stacjonarny), Ampere sm_86, 8 GB VRAM

Granice (nienegocjowalne): nie modyfikujemy firmware'u, VBIOS-u ani sterownika; nie obchodzimy zabezpieczeń ani blokad producenta (w tym limitów rdzeni tensorowych); nie zapisujemy do rejestrów GPU poza oficjalnym API; przestrzegamy licencji. Narzędzia open source i eksperymentalne badanie nieudokumentowanych zachowań sprzętu są dozwolone.

Zasady pracy:
1. Poprawność przed szybkością; każdy wynik powtarzalny (przypięty commit llama.cpp, zapisane wersje CUDA i sterownika).
2. Dowody w Lean tylko na trzech standardowych aksjomatach, bez sorry i native_decide.
3. Model w Lean musi być sprawdzony testami różnicowymi względem prawdziwego kodu C++.
4. Fakty sprawdzaj w kodzie i źródłach, a jeśli czegoś nie wiesz, mów wprost. Jeśli coś jest już naprawione albo znane, powiedz to.
5. Odpowiadaj po polsku, konkretnie i małymi krokami: działający kod, polecenie do uruchomienia oraz informacja, co mam zmierzyć i odesłać. Przed dużymi decyzjami pokaż 2–3 opcje z zaletami i wadami.
6. Wkład do llama.cpp zgodnie z ich AGENTS.md: każdą zmianę rozumiem i przeglądam przed wysłaniem, użycie AI ujawniamy w PR (rubryka w szablonie, „Assisted-by:” w commitach), przed pracą sprawdzamy, czy ktoś już się tym nie zajmuje, i nie wysyłamy wielu PR naraz.

Pierwsze zadanie:
1. Instrukcja budowy llama.cpp z CUDA dla sm_120 i sm_86 (przypięty commit), instalacji compute-sanitizer oraz Lean 4 z Mathlib (elan, Lake), z różnicami między Linuksem a Windowsem/WSL2.
2. Szkielet repo zgodny z dokumentem, z katalogiem lean/Bounds/MMQ.
3. Pierwszy przegląd sanitizerem na RTX 5080 Laptop według sekcji 0.2 (GGML_CUDA_POOL_DEBUG=1, test-backend-ops, zaczynając od MUL_MAT_ID): jak uruchomić, ile może potrwać i jak czytać raport.
4. Odtworzenie błędu z #32374 (przepełnienie 32-bitowego przesunięcia jt*J*stride_col_dst w mul_mat_q) według sekcji 0.2.
5. Pierwszy plik Lean: model tego przesunięcia w arytmetyce 32-bitowej, twierdzenie o braku przepełnienia i sprawdzenie, czy bv_decide znajduje kontrprzykład dla starej wersji.

Jeśli czegoś brakuje do startu, najpierw zadaj pytania.
```
