# 2026-11-30: start Projektu 1

Notatka robocza po polsku. Sesja bez karty: wszystko poniżej pochodzi z lektury kodu llama.cpp, z dokumentacji i z Lean. Nic nie było uruchamiane na GPU.

Wersje: llama.cpp `0f72a8695adfe759481a4e2f46b440e71fd255f2` (tag `b12867`), Lean 4.36.0, Mathlib `v4.36.0` (zadeklarowany, jeszcze nieimportowany).

## 1. Model przesunięcia `offset_dst` (#32374)

**Hipoteza.** Wyrażenie sprzed #32374 przepełnia `int` dla kształtu testowego z upstream, a wyrażenie po poprawce jest dokładne dla każdego wyniku 2D.

**Wynik.** Potwierdzone w `lean/Bounds/MMQ/DstOffset.lean`, wszystko na trzech standardowych aksjomatach. Sprawdzają to bramka w `lean/Bounds.lean` oraz, niezależnie od niej, powtórne sprawdzenie przez jądro (`lake env leanchecker Bounds`) i audyt aksjomatów w sędzi z `propozycje-do-harness/lean-judge/` (sekcja 7):

- `offsetDst64_exact`: wersja 64-bitowa nie ma przepełnienia i zwraca dokładne przesunięcie, przy nieujemnych składnikach, indeksie kolumny `jt*J` mieszczącym się w `int` i przesunięciu poniżej 2^63.
- `offsetDst64_exact_2d`: dla wyniku 2D (`wt = zt = 0`) wystarczy, że `jt*J` i liczba wierszy są poprawnymi wartościami `int`. Bez żadnego założenia o rozmiarze wyniku.
- `offsetDst32_exact`, `offsetDst32Overflow_2d_iff`: wersja 32-bitowa była poprawna poniżej 2^31, a dla wyniku 2D przepełnia się dokładnie wtedy, gdy przesunięcie kafelka sięga 2^31.
- `Case32374`: kształt 248320 × 8960. Przy `J = 128` przepełniają się kafelki 68 i 69; dla każdej szerokości `J = 8…128` przepełnia się ostatni kafelek. Przy arytmetyce z zawijaniem kafelek 68 dostaje przesunięcie −2 133 590 016 zamiast 2 161 377 280; w C++ przepełnienie to zachowanie niezdefiniowane, więc kernel nie musi dać dokładnie tej liczby.

`bv_decide` znajduje kontrprzykład dla wersji 32-bitowej: `jt = 68` dla kształtu testowego (jedyny przy `jt < 69`, sprawdzany przy każdej budowie przez `#guard_msgs`) oraz `jt = 3, J = 3, sCol = 691434269` w ogólnym przeszukaniu 2D.

**Wniosek.** Model zgadza się z opisem poprawki i z komentarzem przy teście („column tiles starting past column 8648”). Zostaje sprawdzenie na karcie (`docs/projekt1/03-odtworzenie-32374.md`).

**Wierność modelu.** W chmurze, na CPU: wyrażenia skopiowane dosłownie z `mmq.cuh` na commitach `d4f5c260^` i `d4f5c260`, skompilowane `g++ -fwrapv` (`-O0` i `-O2`), porównane z modelem na 21 796 wejściach (kształt testowy dla wszystkich `J`, wartości brzegowe, kształty wokół 2^31, 2^32 i 2^33, losowe). Zgodne wartości obu wersji i obie flagi przepełnienia; 15 020 wejść z przepełnieniem 32-bitowym, 10 001 z 64-bitowym, 5 019 takich, w których przepełnienie znika po poprawce. To test na CPU, nie na kernelu GPU. Pliki są w `propozycje-do-harness/difftest-dst-offset/` poza repo, bo `harness/` zmienia człowiek. Po audycie (sekcja 7) test sprawdza też kod źródłowy (cztery miejsca, typy operandów), liczy flagi przepełnienia typami sprawdzającymi zamiast ręcznie przepisanej listy węzłów i ma kontrole negatywne.

Poza repo, tylko jako kontrola: `bv_decide` dowodzi braku przepełnienia wersji 64-bitowej dla wyniku 2D w ok. 3 s. Nie trafia do biblioteki, bo taki dowód zależy od dodatkowego aksjomatu.

## 2. Rozbieżności między dokumentem v0.5, `CLAUDE.md`, `START.md` a kodem i narzędziami

1. **`bv_decide` a zasada trzech aksjomatów.** Sekcje 0.1 i 0.2 (punkt 5) dokumentu zakładają dowody przez `bv_decide`. W Lean 4.36.0 cel zamknięty przez `bv_decide` z użyciem solvera SAT zależy od aksjomatu `<nazwa>._native.bv_decide.ax_…` (certyfikat SAT sprawdza skompilowany kod), tak jak przy `native_decide`. Cel, który domyka sama normalizacja wstępna (np. `x &&& x = x`), takiego aksjomatu nie dostaje. Przyjęte rozwiązanie: `bv_decide` tylko do szukania kontrprzykładów, dowody przez `omega`, `decide` i lematy.
2. **`-o MUL_MAT_ID` w `CLAUDE.md` i sekcji 0.2.** Filtr dopasowuje dokładną nazwę operacji. Warianty `MUL_MAT_ID_W4A4`, `MUL_MAT_ID_W4A8`, `MUL_MAT_ID_PREC_*` są pomijane, a test z #33136 to `MUL_MAT_ID_W4A4`. Trzeba `-o 'MUL_MAT_ID.*'`.
3. **Pamięć dla testu #32374.** Sekcja 0.2 mówi o 8,9 GB wyniku. Przebieg z porównaniem potrzebuje według lektury kodu testu ok. 36 GB pamięci hosta w szczycie (szacunek, niezmierzony).
4. **compute-sanitizer w WSL2.** `START.md` (paczka startowa, nie ma go w repo) podaje status „preview”. Aktualny przewodnik NVIDII (13.5, 2.11.2026) podaje go jako wspierany; przewodniki do 13.4 włącznie podawały „Preview Support” (poprawione 1.12, sekcja 8).
5. **`AGENTS.md` llama.cpp** na przypiętym commicie zgadza się z `CLAUDE.md`. Ma też reguły, których w `CLAUDE.md` nie ma: nowy autor (bez scalonego PR) może mieć tylko jeden otwarty PR naraz; przed `git push` trzeba przejść `skills/code-review/SKILL.md`; opis PR ma narzuconą strukturę (dwa krótkie zdania, potem 1–3 akapity, reszta w `<details>`); w kodzie tylko ASCII.
6. Wiadomość startowa mówi o wersji 0.4 dokumentu, załączona jest 0.5. Pracowałem na 0.5.

Zgodne z kodem: commity i przypadki testowe z sekcji 0.2, rozmiary zmian z tabeli w 0.7 (#32374: +7/−4, #33136: +4/−2), `can_use_q4` w `mmq.cu`, zamiana 120 na 120a w CMake, `-lineinfo` przy `GGML_CUDA_DEBUG`.

## 3. Kandydaci do sprawdzenia (hipotezy)

Oba wynikają z lektury kodu na przypiętym commicie przy pisaniu modelu. **Nie są potwierdzone na karcie. Nie sprawdziłem przez `gh`, czy ktoś już nad nimi pracuje** (w tej sesji nie miałem dostępu do API GitHuba; wyszukiwanie w sieci nie pokazało takiego PR, ale to nie jest dowód).

### K1. Indeks zapisu wyniku w MMQ jest nadal 32-bitowy

- Miejsca: `mmq.cuh` linie 504, 566, 576 (`dst[ids_dst[j]*stride + i] = …`) i korekta stream-k, linie 1423 i 1460. `ids_dst[j]`, `stride` i `i` są typu `int`, więc iloczyn liczy się w 32 bitach. #32374 poszerzył tylko przesunięcie początku kafelka.
- Ścieżka MoE: tu `offset_dst` jest zerowane, a `ids_dst[j]` to pełny indeks kolumny wyniku (`mmid.cu` linia 58: `it*n_expert_used + iex_used`). Iloczyn przepełnia się więc dla kolumn zaczynających się od elementu 2^31, czyli gdy wynik MUL_MAT_ID ma ponad 2^31 elementów.
- Ścieżka gęsta: `ids_dst[j] = j < J`, więc potrzeba ok. 16,9 mln wierszy wyniku przy `J = 128`. Nierealne dla modeli językowych.
- Przykładowy kształt MoE: `test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64)`. Wynik ma 8256 × 8 × 32832 = 2 168 487 936 elementów (8,7 GB). Indeks `ids_dst[j]*stride + i` przekracza `INT_MAX` od elementu 2^31, czyli od wiersza 7232 kolumny 260 111 (token 32 513, ósmy ekspert); od kolumny 260 112 (token 32 514) przepełnia się już sam iloczyn. Ten sam kształt z typem F32 jest już w wyłączonym bloku testów (dodany w #30072 dla backendu Metal); komentarz przy nim podaje próg dla przesunięcia tokenu: tokeny od 32 514.
- Znaczenie praktyczne: małe. Potrzeba `wiersze × n_expert_used × tokeny w ubatch > 2^31`, czyli bardzo dużego ubatch. Ta sama klasa co #32374 i co poszerzenia z #32965, które objęły też przesunięcia nieprzepełniające się przy dzisiejszych kształtach.
- Wykonalność: wynik 8,7 GB mieści się na RTX 5080 Laptop; pamięć hosta jak przy #32374 (ok. 35 GB).
- Co trzeba zrobić przed jakimkolwiek zgłoszeniem: sprawdzić duplikaty poleceniami z `AGENTS.md`, zamodelować indeks zapisu w Lean (kształty graniczne), uruchomić na karcie przed i po poszerzeniu do `int64_t`.

### K2. Kroki kanału i próbki są zawężane do `int` na granicy kernela

- Host liczy `stride_channel_dst` i `stride_sample_dst` jako `int64_t` (`mmq_args`, `mmq.cuh` linie 1468–1469), a parametry kerneli są typu `int` (linie 1030–1031, 1326–1327).
- Dla kształtu z #32374 oba kroki wynoszą 2 224 947 200 i po zawężeniu −2 070 020 096 (`Case32374.strideNarrowed_toInt`). Jest to nieszkodliwe, bo `zt = wt = 0`.
- Przy co najmniej dwóch kanałach i ponad 2^31 elementów na kanał przesunięcie byłoby błędne. Wynik musiałby mieć ponad 16 GiB, więc na naszym sprzęcie nie da się tego sprawdzić, a w llama.cpp taki kształt raczej nie występuje.

## 4. Do decyzji

1. System na laptopie: natywny Linux, WSL2 czy Windows (`docs/projekt1/01-srodowisko.md`).
2. Ile RAM ma laptop. Od tego zależy, czy wariant „po poprawce” testu #32374 przejdzie bez pliku wymiany.
3. Czy przyjąć do `harness/` test różnicowy i skrypt do sanitizera z `propozycje-do-harness/`.
4. Czy do `CLAUDE.md` dopisać reguły z punktu 2.5.
5. Licencja repo.

## 5. Następne kroki (propozycja kolejności)

1. Na karcie: środowisko, próbka sanitizera (81 przypadków NVFP4), odtworzenie #32374.
2. Odtworzenie #33136 pod sanitizerem i model alokacji `src1_scale` z zapasem `J−1` w Lean.
3. Model indeksu zapisu (K1) i decyzja, czy sprawdzać go na karcie.

## 6. Poprawki po zewnętrznej recenzji (30.11, wieczór)

Recenzja statyczna wskazała trzy rzeczy. Sprawdzone:

1. **Test z `fail_if_success` był za słaby. Racja.** Potwierdzone doświadczalnie: ta sama konstrukcja przechodzi na prawdziwym stwierdzeniu, dla którego solver przekracza limit czasu (kontrprzykład nie istnieje), i wtedy, gdy blok kończy się błędem jeszcze przed `bv_decide`. Zamiana na `#guard_msgs (substring := true)` z tekstem `error: The prover found a counterexample`. Kontrola: timeout, udany dowód i niezwiązany błąd wywalają teraz budowę.
2. **`sanitize.sh` bez `--error-exitcode`. Racja.** Bez tej opcji przebieg, w którym testy przechodzą, a sanitizer zgłasza błędy, kończy się kodem 0. Dodane `--error-exitcode 3` (nie 1, żeby odróżnić od nieudanego testu) i drugi, niezależny odczyt z logu.
3. **Dowód przesunięcia to nie dowód bezpieczeństwa kernela. Racja**, i tak było opisane w sekcji „Scope” pliku `DstOffset.lean`. To zakres kroku, nie błąd. Kandydat K1 pokazuje, że ta różnica jest realna: indeks zapisu liczy się w 32 bitach niezależnie od poprawnego przesunięcia.

Ten sam wzorzec co w punkcie 1 znalazłem w `integration/repro-32374/repro.sh`: skrypt zawsze zwracał 0, a naiwna poprawka („wariant przed poprawką ma się nie udać”) uznałaby każde niepowodzenie za odtworzenie, także brak pamięci. Teraz werdykt jest czytany z logu i rozróżnia błąd dostępu, różnicę wartości i niepowodzenie z innego powodu (`INCONCLUSIVE`). Logika sprawdzona na syntetycznych logach zbudowanych z formatów z kodu źródłowego, nie na wyjściu z karty.

**Wniosek ogólny.** Test, który ma potwierdzić oczekiwaną porażkę, musi rozpoznawać jej rodzaj. „Nie udało się” to za mało.

## 7. Audyt własnych sprawdzeń (30.11, noc)

Powód: zewnętrzna recenzja znalazła test, który przechodził z niewłaściwego powodu. Sprawdziłem więc wszystko, co w paczce coś „sprawdza” albo „stwierdza”. Metoda: dla każdego sprawdzenia zbudować przypadek, w którym chroniona własność jest złamana, i zobaczyć, czy sprawdzenie to wykrywa. Każdy wynik poniżej pochodzi z uruchomienia, chyba że napisano inaczej.

**Hipoteza.** Skoro jedno sprawdzenie przechodziło pusto, to inne też mogą.

**Wynik.** Potwierdzona. Znalezione i poprawione:

| Nr | Miejsce | Co było źle | Dowód | Poprawka |
|---|---|---|---|---|
| 1 | bramka aksjomatów | literówka w nazwie biblioteki dawała „0 declarations checked, standard axioms only” | uruchomione | błąd, gdy nie ma deklaracji albo katalogu biblioteki |
| 2 | bramka aksjomatów | plik niezaimportowany w `Bounds.lean` nie był ani kompilowany, ani sprawdzany | plik z fałszywym twierdzeniem przechodził | bramka wywala budowę, gdy plik z `Bounds/` nie jest zaimportowany |
| 3 | bramka i `#print axioms` | `example` z `sorry` dawał tylko ostrzeżenie | uruchomione | `warningAsError = true` w `lakefile.toml` |
| 4 | bramka i `#print axioms` | deklaracja dodana metaprogramem z opcją `debug.skipKernelTC` przechodzi budowę, bramkę i `#print axioms` („does not depend on any axioms”), a „dowodzi” `1 = 2` | uruchomione | nie da się naprawić w bibliotece; wykrywa to `lake env leanchecker Bounds` i sędzia (niżej) |
| 5 | bramka | `example` zamknięty przez `native_decide` albo `bv_decide` przechodzi (nie jest zapisywany w środowisku) | uruchomione | opisane jako ograniczenie bramki; wykrywa to skan źródeł w sędzi |
| 6 | każde sprawdzenie w bibliotece | osłabione twierdzenie (np. z dodatkowym założeniem `False`) przechodzi wszystko | uruchomione | zatwierdzana przez człowieka migawka twierdzeń i definicji w sędzi |
| 7 | test różnicowy | flagi przepełnienia po stronie C++ liczyła ręcznie przepisana lista węzłów, ta sama co w modelu (błąd wspólny byłby niewidoczny) | lektura | typy sprawdzające: flagi wynikają z prawdziwego wyrażenia i reguł C++; wynik bez zmian (PASS, te same liczby) |
| 8 | test różnicowy | sprawdzał tylko pierwsze z czterech miejsc w `mmq.cuh` i zakładał typy operandów | lektura | `check_source.py`: cztery miejsca, to samo wyrażenie, typ `offset_dst`, operandy `int`, trzy commity |
| 9 | test różnicowy | pusty generator wejść dawał PASS; brak automatycznej kontroli negatywnej; model mógł być nieaktualny względem źródeł | uruchomione | liczniki wejść i klas, trzy błędne warianty modelu muszą zostać wykryte, `lake build` przed testem |
| 10 | `check_source.py` (nowy) | miejsce przepisane na inną postać wypadało ze sprawdzenia zamiast je wywalić | znalezione własnym testem negatywnym | szersze rozpoznawanie miejsc i porównanie ich liczby między commitami |
| 11 | `sanitize.sh` | „clean” przy kodzie 0 bez dowodu, że testy się wykonały i że sanitizer coś podsumował; nie sprawdzał, czy build ma pulę debugową | atrapy | werdykt z dowodów w logu, `INCONCLUSIVE` (kod 4), 16 scenariuszy na atrapach |
| 12 | `sanitize.sh` | liczby „przeszło/wykonano” zamienione miejscami w komunikacie; logi z tej samej sekundy nadpisywały się | znalezione testem | poprawione |
| 13 | `repro.sh` | werdykt także dla backendu innego niż CUDA; `OK` przy niezerowym kodzie liczone jako sukces; worktree z lokalnymi zmianami budowany bez ostrzeżenia | syntetyczne logi | `INCONCLUSIVE`, kontrola worktree i wyrażenia w `mmq.cuh` przed budową |
| 14 | `hw/collect_env.sh` | nie mówił, czy klon llama.cpp jest na przypiętym commicie | lektura | linia `at_pinned_commit` |
| 15 | `01-srodowisko.md` | wpisana na sztywno liczba deklaracji (70), nieaktualna po pierwszej zmianie | lektura | wzorzec zamiast liczby |
| 16 | `README.md` | „the 64-bit version is proved exact” i „So there is no `sorry`, no `native_decide`…” mówiły więcej, niż było sprawdzone | lektura | zakres i ograniczenia opisane wprost |
| 17 | ten notatnik, K1 | błąd rachunkowy: 2 168 496 128 zamiast 2 168 487 936 elementów | przeliczone | poprawione; pozostałe liczby K1 się zgadzają |
| 18 | `03-odtworzenie-32374.md` | „pod sanitizerem trwałby zbyt długo” podane jak fakt; opis PR przypisany mocniej, niż mówi strona | lektura, ponowne pobranie strony PR | „nie wiem”; opis PR mówi tylko, że test nie przechodzi na masterze |
| 19 | `01-srodowisko.md` | trzy zdania o toolkicie 13.x mocniejsze niż źródło: „wymaga sterownika 580”, „od wersji 13 instalator dla Windows nie zawiera sterownika”, „obsługuje architektury od Turinga wzwyż” | ponowne pobranie stron NVIDII | brzmienie jak w źródle: 580 to próg zgodności wersji pobocznych (wydaniu 13.5 odpowiada gałąź R620), sterownik poza toolkitem na Windows od 13.1, usunięcie Maxwella, Pascala i Volty zapisane przy cuFFT 13.0 |

Pozostałe fakty z dokumentacji NVIDII w `01` i `02` pobrałem ponownie i się zgadzają: opcje sanitizera i ich wartości domyślne, poprawki dla Blackwella w wydaniu 2026.3, znany problem z kanałami IMEX, próg SM 7.5, status sanitizera w WSL2 i brak zrzutów pamięci, wycofane repozytorium `wsl-ubuntu`, ograniczenia `nvidia-smi` w WSL2. Liczby przypadków testowych z tabeli w `02` przeliczyłem ponownie (bez zmian).

**Sędzia Lean (propozycja do `harness/`).** `propozycje-do-harness/lean-judge/run.sh` pracuje na świeżej kopii `lean/` i nie korzysta z bramki. Siedem sprawdzeń: konfiguracja budowy, zależności, skan źródeł, czysta budowa, `leanchecker`, własny audyt aksjomatów i pokrycia, migawka twierdzeń i definicji. `selftest.sh` psuje kopię biblioteki na 29 sposobów i sprawdza, które sprawdzenia padają; wynik z 30.11 jest w `propozycje-do-harness/README.md`.

**Zaobserwowane przy okazji.**

- `leanchecker` raz na kilkadziesiąt uruchomień zakończył się błędem segmentacji w `libleanshared.so` (kod 139), a 12 kolejnych powtórzeń przeszło. Przyczyny nie znam. Sędzia powtarza uruchomienie do trzech razy przy kodzie powyżej 128 i zapisuje to w wyniku.
- Twierdzenie zamknięte przez `native_decide` przechodzi `leanchecker` (jądro akceptuje aksjomat `Lean.ofReduceBool`), więc powtórne sprawdzenie nie zastępuje audytu aksjomatów. Potrzebne są oba.

**Czego ten audyt nie obejmuje.**

- Nic nie było uruchamiane na GPU. `sanitize.sh` i `repro.sh` są sprawdzone na atrapach i syntetycznych logach zbudowanych z formatów z kodu źródłowego i z dokumentacji NVIDII. Format podsumowania synccheck jest nieznany.
- Sędzia nie jest piaskownicą. Budowa biblioteki Lean wykonuje jej kod (makra, elaboratory). Skan źródeł to lista znanych nazw. W środowisku wrogim sędzię trzeba uruchamiać w kontenerze na świeżym klonie.
- Migawka wykrywa zmianę twierdzenia, ale to człowiek ocenia, czy twierdzenie mówi coś użytecznego.
- Zasada 2 w `CLAUDE.md` każe sprawdzać aksjomaty przez `#print axioms`. Punkt 4 pokazuje, że to nie wystarcza. Zmiana brzmienia zasady należy do właściciela pliku.

**Wniosek.** Sprawdzenie liczy się dopiero wtedy, gdy pokazano, że potrafi się nie udać, i gdy „nie udało się” ma rozpoznany powód. Sędzia nie może być częścią kodu, który ocenia.

## 8. Recenzja całości od zera (1.12)

Powód: prośba o recenzję całego projektu z pozycji najsurowszego recenzenta. Przeczytałem od nowa wszystkie pliki repo i propozycji. Każdą liczbę, commit, numer linii, polecenie i cytat sprawdziłem w kodzie llama.cpp, w Lean albo w źródle; wyniki poniżej pochodzą z uruchomienia, chyba że napisano inaczej.

**Czy repo „udowadnia 1 = 2”?** Nie. Biblioteka przechodzi bramkę, `leanchecker` (jądro Lean) i dwa sprawdzacze z osobnym kodem, dołączone do toolchainu 4.36.0: `nanoda_bin` (w Ruście) i `con-leche` (według jego opisu akceptacja w trybie `--verified` ma dowód, że wyklucza dowód `False`; tego dowodu nie sprawdzałem). Oba przyjęły 20 twierdzeń biblioteki i wszystko, czego używają (2698 i 2427 deklaracji), przy dozwolonych tylko trzech standardowych aksjomatach. Kontrola negatywna: każdy z nich odrzuca bibliotekę z „dowodem” `1 = 2` dodanym z pominięciem jądra, z lokalnym `axiom`, z `native_decide` i z `sorry`. Biblioteka z `1 = 2` z sekcji 7 istniała tylko w kopii roboczej jako atak testowy; w paczce jest wyłącznie jako przypadek testowy sędziego (`selftest.sh`), budowany w katalogu tymczasowym.

Pułapka przy tych narzędziach: eksporter i oba sprawdzacze kończą się kodem 0 także na pustym eksporcie, a eksporter także wtedy, gdy nie znajdzie podanej nazwy (wypisuje tylko `PANIC`). Sędzia sprawdza więc, że eksporter nie zgłosił błędu, że nanoda wypisał każde oczekiwane twierdzenie i że oba liczniki są większe od zera.

**Znalezione i poprawione** (numeracja ciągła z sekcją 7):

| Nr | Miejsce | Problem | Dowód | Poprawka |
|---|---|---|---|---|
| 20 | `01-srodowisko.md` | „Preview Support” trwało w przewodnikach do 13.4 (wrzesień 2026), nie do 13.1. Ten błąd wprowadziłem 30.11, a wiersz 19 sekcji 7 twierdził, że status sprawdziłem | przewodniki 13.1, 13.2, 13.3, 13.4 i 13.5 pobrane | poprawione; `START.md` miał rację dla toolkitu 13.4 i starszych |
| 21 | `scan_tokens.py` (sędzia) | skaner nie znał składni Lean: kod za literałem znakowym `'"'`, w surowym napisie `r#"…"#`, w nazwie `«a"b»`, w interpolacji `s!"{…}"` i `axiom` po `in` w tej samej linii były niewidoczne | 6 z 15 przygotowanych ataków przeszło przez skaner z v3 | mały lekser; wykrywa wszystkie 15; 5 nowych przypadków w `selftest.sh` |
| 22 | sędzia | `leanchecker` używa tego samego jądra co Lean, więc nie było sprawdzenia przez niezależną implementację | — | nowe sprawdzenie `kernels` (nanoda, con-leche, con-ron) z kontrolą, że nic nie zostało pominięte |
| 23 | `02-przeglad-sanitizerem.md` | brak ograniczenia metody: tensory przypadku leżą w jednym buforze, więc dostęp za końcem tensora w sąsiedni tensor memcheck przepuści mimo puli debugowej | `ggml_backend_alloc_ctx_tensors` w `test-backend-ops.cpp`, `[TAG_ALLOC_SIZE_EXPAND]` w `ggml-cuda.cu` | dopisane |
| 24 | `hw/collect_env.sh` | brak zmiennych `GGML_*`/`CUDA_*` i opcji CMake, choć zasada 1 każe zapisywać flagi kompilacji; wersja compute-sanitizer brana z pierwszej linii wyjścia (prawdopodobnie jest tam nazwa, a wersja dalej; na prawdziwym programie niesprawdzone) | lektura | zmienne, opcje z `CMakeCache.txt`, `compute_cap`, linia z „Version” |
| 25 | notatnik, K1 | próg niedokładny: indeks przekracza `INT_MAX` od wiersza 7232 kolumny 260 111 (token 32 513), nie dopiero od kolumny 260 112 | przeliczone | poprawione |
| 26 | notatnik, sekcje 1 i 2 | wartość −2 133 590 016 bez zastrzeżenia, że to arytmetyka z zawijaniem; 36 GB podane jak pomiar; odwołania do `START.md`, którego nie ma w repo | lektura | dopisane |
| 27 | `03-odtworzenie-32374.md` | „podobne liczby” 45 i 36 GB bez wyjaśnienia różnicy | `git blame` komentarzy w `test-backend-ops.cpp` | wyjaśnienie (moja hipoteza: pamięć wspólna na Macu) |
| 28 | `repro.sh`, `sanitize.sh` | nieużywana zmienna, niepełny opis kodów wyjścia, `SANITIZER_ARGS` dzielone bez `read -a`, prefiks `=========` wpisany na sztywno | shellcheck, lektura | poprawione |
| 29 | moje poprawki z tej rundy | (a) odwrócony apostrof w nowym przypadku testowym: bash wykonał `axiom` jako polecenie, a test przeszedł z okrojonym wzorcem; (b) poprawka stylu w `gen_inputs.py` zmieniła kolejność losowań, czyli wejścia testu | ostrzeżenie bash; porównanie SHA-256 wyjścia | poprawione; wejścia znów identyczne bajt w bajt z v3 |
| 30 | `repro.sh` (moja poprawka z 30.11) | sprawdzenie źródła przed budową liczyło 1 z 4 miejsc `offset_dst` w wariancie „przed”, bo trzy są wyrównane dodatkowymi spacjami; przechodziło, a log podawał „1 offset_dst sites” | log trybu `DRY=1` porównany z wynikiem `check_source.py` | wzorce odporne na spacje, wymagane dokładnie 4 miejsca; po zmianie jednego miejsca skrypt się zatrzymuje |

**Sprawdzone i zgodne:** numery linii w `mmq.cuh` (cztery miejsca `offset_dst`, parametry kerneli, `mmq_args`, indeks zapisu), rozmiary i rodzice commitów #32374 i #33136, przypisanie komentarzy 45 GB i 36 GB do #30072 i #33044, twierdzenie o #32965 (opis PR), wybór MMQ dla kształtu testowego na sm_120 (`turing_mma_available`), wszystkie liczby przypadków z `02`, pierwsza budowa paczki na czystej maszynie (27 s, 9 pakietów, 199 MB), test różnicowy (PASS przy `-O0` i `-O2`, te same liczby co 30.11).

**Uwagi bez poprawki, do Twojej decyzji:**

1. Dużo infrastruktury, zero wyników z karty. Następny krok to uruchomienia na RTX 5080 (`01`–`03`), nie kolejne skrypty.
2. Biblioteka dowodzi faktów o jednym wyrażeniu, nie o granicach pamięci. Pierwsze twierdzenie, które naprawdę dotyczy pamięci, to indeks zapisu z rozmiarem bufora (K1).
3. Luka z wiersza 23 to też pomysł na wkład upstream: tryb `test-backend-ops`, w którym każdy tensor dostaje własną alokację.
4. Zasada 2 w `CLAUDE.md` każe sprawdzać aksjomaty przez `#print axioms`; sekcja 7 pokazała, że to nie wystarcza. Propozycja brzmienia: „`lake build`, `lake env leanchecker Bounds` i niezależne sprawdzacze z sędziego”.
5. Repo nie ma licencji ani CI. Bez CI nic nie pilnuje, że opublikowany stan przechodzi sędziego.
6. Mathlib jest zadeklarowany, ale nieużywany: 9 pakietów i 199 MB przy każdej świeżej budowie.
7. Dokumenty w `docs/projekt1/` i notatnik są po polsku, a `CLAUDE.md` każe pisać teksty publiczne po angielsku. Zależy, czy te pliki uznasz za publiczne.
8. Drobiazg: w `offsetDst64_exact` założenie `jt*J < 2^31` jest zbędne (w 64 bitach ten iloczyn się nie przepełnia). Twierdzenie jest prawdziwe, tylko słabsze, niż mogłoby być.

**Wniosek.** Najsłabsze miejsca nie były w dowodach, tylko w tym, co dowody otacza: w narzędziach, które przechodzą na pustych danych, i w zdaniach, które twierdzą więcej, niż sprawdzono. Każde nowe sprawdzenie dostaje teraz kontrolę negatywną i kontrolę, że nie przeszło na pustym wejściu.

## 9. Dwie recenzje zewnętrzne (1.12, przed południem)

Powód: recenzja metodologiczna od Gemini (bez dostępu do treści plików, tylko notatnik i lista plików w ZIP-ie) i recenzja sześciu plików od OpenAI, z przypadkami kontrolnymi. Każdy punkt sprawdziłem w kodzie albo uruchomieniem. Przypadki kontrolne, ich skrypty i wyniki dla v4 i dla obecnej wersji są w `propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/`.

**OpenAI: pięć potwierdzonych miejsc, w których narzędzie mogło zgłosić sukces bez dowodu**, i jedno zdanie w dokumentacji. Wszystkie odtworzone na v4 i poprawione:

| Nr | Miejsce | Problem | v4 → teraz |
|---|---|---|---|
| 31 | `sanitize.sh` | „clean” przy uciętej linii `ERROR SUMMARY:`, przy podsumowaniu racecheck w przebiegu memcheck i przy wynikach backendu CPU, gdy żądano `CUDA0`. Skrypt liczył linie z dowolnego miejsca logu. Dodałem cztery podobne przypadki: dwa podsumowania, brak banera, wyniki innego backendu, brak nagłówka backendu | 7 z 19 przypadków kontrolnych dawało `clean` zamiast `INCONCLUSIVE`; teraz 19/19. Teraz liczy się tylko blok żądanego backendu i dokładnie jedna pełna linia podsumowania żądanego narzędzia. Na prawdziwym `test-backend-ops` (build bez CUDA, `BACKEND=CPU`): `clean`, a filtr bez dopasowań daje kod 4 |
| 32 | `repro.sh`, werdykt | „illegal memory access” liczone jako odtworzenie bez śladu, że trwał badany przypadek (np. błąd przy inicjalizacji); `OK` bez linii podsumowania jako zaliczenie; w trybie `DRY` dwa wybrane przypadki jako „dokładnie jeden” | 6 z 14 przypadków kontrolnych źle; teraz 14/14 |
| 33 | `repro.sh`, plik testów | plik był wyłączony z kontroli zmian, a potem nadpisywany, więc ręczna edycja w starym worktree ginęła | v4: edycja tracona; teraz skrypt się zatrzymuje i ją zostawia |
| 34 | `check_source.py` | brany był tylko ostatni wyraz typu: `unsigned int wt` czytane jako `int`; tak samo `unsigned long long offset_dst` wypadało ze sprawdzenia zamiast go wywalić | v4: oba kod 0; teraz oba kod 1, trzy prawdziwe commity dalej 0 |
| 35 | sędzia, `--approve` | nieudany zapis migawki dawał `RESULT: approved` i kod 0 | teraz `FAIL` |
| 36 | sędzia, `kernels` | porównanie liczby wydrukowanych twierdzeń, choć opis (sekcja 8) mówi o każdej nazwie. Kontrola: nanoda drukuje jedno twierdzenie pod inną nazwą | v4: `PASS`; teraz `FAIL` (porównanie nazw) |
| 37 | `ref.cpp` | niepełny ostatni wiersz pomijany z kodem 0; pola z dwóch wierszy łączone w jeden rekord; to samo przy pustym wierszu i braku końca linii | v4: 5 z 7 kontroli z kodem 0; teraz kod 3. Wynik na wygenerowanych wejściach bajt w bajt ten sam. Pełny test różnicowy porównuje liczbę wierszy, więc wynik z 30.11 to nie zmienia (tak też napisał recenzent) |
| 38 | `03-odtworzenie-32374.md` | „Kernel pisałby ok. 8,5 GB przed buforem” jako fakt | poprawione: to wynik modelu z zawijaniem; przy przepełnieniu ze znakiem (UB) adres zależy od kodu z `nvcc` |

Przy wierszu 32 wyszła rzecz, której recenzja nie mogła zobaczyć. `test-backend-ops` wypisuje nazwę przypadku dopiero po jego wykonaniu, więc po przerwaniu programu nazwy w logu nie ma. Do tego log jest plikiem: stdout jest buforowany, stderr nie, a `ggml_abort` opróżnia bufor stdout dopiero po wypisaniu błędu CUDA na stderr (`ggml-cuda.cu:108–117`, `ggml.c:255–256`; domyślny logger pisze na stderr, `ggml.c:316–320`, a `test-backend-ops` go nie zmienia). Komunikat o błędzie stoi więc w logu przed wcześniej wypisanym nagłówkiem urządzenia i sprawdzanie kolejności dawałoby fałszywe `INCONCLUSIVE`. Rozwiązanie: przed testem `test-backend-ops support` z tym samym filtrem (bez uruchamiania kerneli) musi wypisać dokładnie ten jeden przypadek jako obsługiwany, a błąd liczy się, gdy log testu ma nagłówek i opis `CUDA0` oraz nie ma żadnej linii wyniku ani „tests passed”. Sprawdzana jest obecność linii, nie ich kolejność. Tryb `DRY` na prawdziwych buildach obu wariantów: `ok`.

**Gemini: weryfikacja punktów.**

- **Rachunki** (kształt #32374, K1): zgodne, recenzent przeliczył te same liczby.
- **Założenie `jt*J < 2^31` w `offsetDst64_exact`.** W C++ `(int64_t) jt*J*stride_col_dst` to `((int64_t) jt * J) * stride_col_dst`, bo rzutowanie wiąże mocniej niż `*`; `jt*J` liczy się w 64 bitach (`mmq.cuh:1097`). Wariant, którego obawiał się recenzent (`jt*J` w `int`), nie występuje. Dowód bez tego założenia przechodzi na trzech standardowych aksjomatach (`propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/NoHjJ.lean`), więc w tym twierdzeniu jest zbędne. Potrzebne jest w `offsetDst64_exact_2d` (zastępuje tam `hTot`) i w `offsetDst32_exact`: przy `stride_col_dst = 0` i `jt*J = 2^31` wersja 32-bitowa się przepełnia (`decide` w tym samym pliku). Uzasadnienie z punktu 8 sekcji 8 było więc niepełne. Twierdzenia nie zmieniam, opisałem to w jego komentarzu.
- **Przesunięcie w elementach a w bajtach.** Sekcja Scope mówiła już, że arytmetyka wskaźnika nie jest modelowana. Dopisałem, że granica w bajtach wynika z granicy w elementach, której jeszcze nie ma. (Za mocno: poprawka w sekcji 10, wiersz 44.)
- **`g++ -fwrapv` a `nvcc`.** Notatnik i README już to rozróżniały („test na CPU, nie na kernelu GPU”). Dopisałem to wprost w `DstOffset.lean` i `ref.cpp`.
- **Mathlib: nie usunąłem.** Dokument wstępny (linie 60, 444 i 592) wymaga Lean 4 z Mathlib, a dokument zmieniamy tylko na Twoją prośbę. Pomiar do decyzji: bez Mathlib czysta budowa trwa 2,7 s, a `.lake` ma 1,3 MB; z Mathlib 27–37 s i 199 MB, głównie na pobranie.
- **Ponawianie `leanchecker`:** teraz tylko przy kodzie 139. Kontrola: 137 daje teraz jedno uruchomienie zamiast trzech, a 139 nadal trzy.
- **`.ruff_cache/` w paczce v4:** potwierdzone, dwa katalogi. Mój błąd przy pakowaniu: usunięte i dopisane do `.gitignore`; listę plików paczki v5 sprawdziłem pod kątem takich katalogów.
- **`120a`:** CMake na przypiętym commicie sam zamienia `120` na `120a` (`ggml/src/ggml-cuda/CMakeLists.txt:88–105`; `01` już to opisywał). Lista w `00` mówi, jak to sprawdzić i dlaczego `CMakeCache.txt` dalej pokazuje `120`.
- **Skaner jako dług techniczny:** częściowa racja. Twierdzenia chronią niezależnie jądra i migawka. Ale w 11 z 34 ataków samotestu skaner jest jedyną ochroną: `native_decide` i `bv_decide` w `example`, przeszukiwanie kontrprzykładu, usunięcie bramki, `#eval`. Zamrożony, bez rozbudowy.
- **Dysproporcja wysiłku i testy na atrapach:** racja. Skrypty GPU mają status niesprawdzonych prototypów do pierwszego uruchomienia na karcie, a wiersze 31–33 to potwierdzają. Zero wyników z karty nie wynika jednak z wyboru: uruchomienia wymagają Twojego laptopa.
- **K1 i K2:** K2 wstrzymany. Tezy, że K1 wymaga „ekstremalnie dużego ubatch”, nie sprawdzałem dla konkretnych modeli.
- **Nowe dokumenty na prośbę z recenzji:** `docs/projekt1/00-pierwsze-uruchomienie.md` (lista na pierwsze uruchomienie, z linią bazową wydajności i zrzutem SASS) i `04-skale-nvfp4.md` (bufor skal NVFP4 i propozycja twierdzenia o granicach pamięci na koniec projektu 1).

**Do decyzji:** Mathlib (zostawić zgodnie z dokumentem albo usunąć do czasu pierwszego importu); kierunek z `04` (twierdzenie o zapasie `J−1` dla `src1_scale` i `ids_dst`) jako koniec projektu 1 zamiast dalszego K1; zatwierdzenie 20 twierdzeń w sędzi (`--show`, potem `--approve`).

**Wniosek.** Wszystkie pięć błędów z recenzji OpenAI ma ten sam wzorzec: werdykt powstawał z obecności fragmentu tekstu gdziekolwiek w logu albo z liczby linii, a nie z pełnego, jednoznacznego dowodu z właściwego źródła. Przed recenzją uznałem tę klasę za najbardziej prawdopodobne miejsce pozostałych krytycznych błędów i tak było. Teraz każdy werdykt wymaga dowodu przypisanego do właściwego backendu, narzędzia i przypadku. Każda poprawka ma przypadek kontrolny, który na v4 daje zły wynik.

## 10. Druga runda recenzji (1.12, po południu)

Powód: recenzja v5 od OpenAI (uwagi do `repro.sh`, `run.sh`, `00`, `04`, `DstOffset.lean`, `check_source.py` i `ref.cpp`, z opisem przypadków kontrolnych) i recenzja kodu od Gemini z listą zadań. Każdy punkt sprawdziłem na v5 przed poprawką; błędy w kodzie odtworzyłem uruchomieniem. Skrypty kontrolne i ich wyniki dla v5 (albo v4) i dla v6 są w `propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/`.

**OpenAI: znalezione i poprawione** (numeracja ciągła z sekcjami 7–9):

| Nr | Miejsce | Problem | v5 → teraz |
|---|---|---|---|
| 39 | `repro.sh`, werdykt | linie wyniku liczone z całego logu: różnica wartości w bloku `CPU` dawała „as expected” dla `CUDA0` | v5: „as expected”; teraz `INCONCLUSIVE`. Linie wyniku, „tests passed” i `Backend …: OK` liczą się tylko w bloku żądanego backendu, a takie linie innego backendu dają `INCONCLUSIVE` |
| 40 | `repro.sh`, krok `support` | kod wyjścia `test-backend-ops support` nie był sprawdzany, liczył się tylko tekst `SUPPORTED` | v5: kod 2 przechodził; teraz `INCONCLUSIVE`, a `SUPPORTED` musi stać w bloku żądanego backendu |
| 41 | `repro.sh`, błąd CUDA | błąd po linii opisu urządzenia, ale zanim przypadek ruszył (np. przy inicjalizacji), liczony jako odtworzenie | v5: „as expected”; teraz błąd liczy się tylko po linii startowej przypadku na `CUDA0` (opis niżej) |
| 42 | sędzia, `--approve` | `cp` wprost na zatwierdzony plik: zapis przerwany w połowie dawał `FAIL`, ale poprzedniej migawki już nie było | v5: plik obcięty do 1024 B przy `ulimit -f 1`; teraz bez zmian bajt w bajt (plik tymczasowy w tym samym katalogu, porównanie, `mv`) |
| 43 | `04-skale-nvfp4.md` | (a) przesłanka ograniczała `col_low + j`, a indeks skali to `podstawa + col_low + j`, więc bez warunku na podstawę (kanał i próbka) wniosek nie wynikał; (b) zdanie, że wyrażenie liczy się w `int`, było błędne: `nchannels_y` to `uint3` (`mmq.cuh:1030`, `1518`; `common.cuh:1093`), więc `wt*nchannels_y.z*ncols_y` liczy się bez znaku w 32 bitach | typy jak w kodzie; trzy przesłanki (dokładna 32-bitowa podstawa, `0 ≤ podstawa + col_low ≤ N − 1`, `0 ≤ j ≤ J − 1`), z których indeks ≤ N + J − 2 < N + J − 1 (N: liczba kolumn, na które bufor ma skale) |
| 44 | `DstOffset.lean`, komentarz „Scope” | zdanie z sekcji 9 („granica w bajtach wynika z granicy w elementach”) było za mocne, a komentarz nie odróżniał utworzenia wskaźnika od dostępu | teraz: wskaźnik `dst + offset_dst` wolno utworzyć dla przesunięcia od 0 do liczby elementów (jeden za końcem), odczyt i zapis wymagają przesunięcia mniejszego od niej; żadnej z tych granic plik nie dowodzi; granica w bajtach wymaga jeszcze rozmiaru bufora w bajtach. Zmienił się tylko komentarz |
| 45 | `00-pierwsze-uruchomienie.md` | ścieżki względem `external/llama.cpp` (`build-perf/...`) na liście, której reszta idzie z katalogu repo; `| tee` bez `pipefail` (kod wyjścia programu ginął); dwa odczyty zegarów zamiast ciągłego zapisu | wszystko z katalogu repo, jawne `cmake` dla `build` i `build-perf`, `set -o pipefail`, `mkdir -p results/perf`, telemetria co sekundę w tle |
| 46 | `check_source.py` | typ czytany z jednej linii: typ rozbity komentarzem blokowym albo końcem linii nie był rozpoznany, a deklaracja w komentarzu liczyła się jak prawdziwa | v5: 4 z 11 kontroli źle; teraz 0. Lekser usuwa komentarze, napisy i dyrektywy preprocesora; raporty dla trzech prawdziwych commitów bez zmian |
| 47 | `ref.cpp` i `DiffTest.lean` | dwa różne czytniki wejścia: C++ przyjmował `+1`, `\f`, tabulator jako separator pól i `0-1-2-…`, Lean przyjmował `1_000`, a ostatni pełny wiersz bez znaku nowej linii przyjmował tylko Lean | v5: 6 z 19 wierszy czytanych różnie; teraz 0. Ta sama reguła w obu: podział na spacjach, obcięcie spacji, tabulatorów i końców linii na brzegach pól, dokładnie 7 pól postaci `-?[0-9]+`. Wynik na wygenerowanych wejściach bez zmian |
| 48 | skrypty kontrolne | kończyły się kodem 0 także przy niezgodności | teraz kodem 1 |
| 49 | `01`, `03`, `CLAUDE.md` | `cmake --build … -j` bez liczby daje `make` bez limitu zadań (sprawdzone na CMake 3.28); backend CUDA ma ponad 200 plików `.cu`, a WSL2 dostaje domyślnie połowę RAM-u Windows. Znalezione przy pytaniu o RAM w WSL2; błąd przeniosłem z `CLAUDE.md` do swoich plików | w moich plikach `-j 8`, w `CLAUDE.md` propozycja w łatce (niżej) |

**Jak log wiąże wynik z przypadkiem (wiersze 39–41).** `test-backend-ops` wypisuje nazwę przypadku dopiero po jego wykonaniu, a stdout trafia do logu z opóźnieniem (sekcja 9). Łatka testu dopisuje więc jedną linię, która tuż przed obliczeniem wypisuje na stderr `repro-32374: computing MUL_MAT(...) on CUDA0`. Błąd CUDA też idzie na stderr, więc kolejność tych dwóch linii jest kolejnością zdarzeń. Werdykt wymaga trzech dowodów: udanego `support` z tym jednym przypadkiem w bloku `CUDA0`, linii startowej i linii wyniku tylko z bloku `CUDA0`. Brak linii startowej daje `INCONCLUSIVE` także przy wyniku `OK`, bo wtedy uruchomiony program nie pochodzi z przygotowanego pliku testów.

**Odstępstwo od dokumentu.** Sekcja 0.2 mówi tylko o przeniesieniu przypadku poza blok `#if 0`. Linia startowa to dodatkowa zmiana w pliku testów, tylko w worktree, nigdy upstream. Opisana w `03`, sekcje 1 i 4; do Twojej akceptacji.

**Gemini: zadania.**

- Bramka skanu w sędzi: po nieudanym skanie źródeł sędzia nie buduje biblioteki, bo budowa wykonuje jej kod. Samotest uruchamia sędzię w trybie diagnostycznym (`JUDGE_DIAGNOSTIC=1`: budowa mimo nieudanego skanu), żeby wzorzec pokazywał, które inne sprawdzenia wykryłyby zmianę; nowy przypadek `scan_gate` sprawdza tryb domyślny.
- `00`: telemetria karty co sekundę w tle, zrzut PTX obok SASS, uwaga o `llama-bench` na prawdziwym modelu.
- `review-bundle-nvfp4.md` (poza repo): pełne `00` i `04` oraz cytaty z numerami linii z `mmq.cu`, `mmq.cuh` i `common.cuh` na przypiętym commicie i, dla porównania, na rodzicu #33136, z SHA-256 plików. Nowych plików `.lean` dla `src1_scale` nie zaczynałem.
- Zmiany w plikach właściciela przygotowałem jako łatki w `zmiany-do-zatwierdzenia/` (obok repo), niczego nie stosując: `claude-md.patch` (zasada 2, `-j 8`, filtr `-o 'MUL_MAT_ID.*'`) i `bez-mathlib.patch` (z trzema liniami dokumentu wstępnego). Obie stosują się w dowolnej kolejności. Bez Mathlib sędzia i samotest przechodzą, a 37 linii `DECL` migawki jest identycznych (zmieniają się tylko linie `CONF` konfiguracji).

**Sprawdzone ponownie na v6.** `lake build` od zera (4 s) i `lake env leanchecker Bounds`: bez błędów. Sędzia: 8 × `PASS`, a zatwierdzona migawka jest identyczna bajt w bajt z migawką v5, więc zatwierdzenie obejmie te same 37 twierdzeń i definicji. Samotest sędziego: 37 przypadków, wszystkie zgodne (w tym nowy `scan_gate`). Test różnicowy: `PASS` przy `-O2` i `-O0`, te same liczby co 30.11. Tryb `DRY` na prawdziwych buildach obu wariantów: `ok`, a obie binarki zawierają linię startową. Wszystkie skrypty kontrolne: 0 niezgodności. Na paczce rozpakowanej do pustego katalogu powtórzone: budowa, `leanchecker`, sędzia (8 × `PASS`) i samotest (37/37); obie łatki z `zmiany-do-zatwierdzenia/` stosują się tam w dowolnej kolejności.

**Zaobserwowane przy okazji.** Worktree przygotowany przez `repro.sh` z v5 ma plik testów bez linii startowej. v6 traktuje go jak ręczną edycję: zatrzymuje się i podaje polecenie przywracające plik. Na karcie niczego jeszcze nie uruchamiałeś, więc to Cię nie dotyczy. Do tego ruff 0.16.9 z domyślnymi regułami zgłaszał w plikach sędziego trzy uwagi stylu, obecne już w v5 (`check=False` w `subprocess.run`, nawiasy przy sklejanym wyrażeniu regularnym, `re.DOTALL` zamiast `re.S`). Poprawione bez zmiany działania: wzorce i funkcje skanera porównane programowo przed i po są identyczne, a samotest na rozpakowanej paczce v6 dał ponownie 37/37.

**Odpowiedzi na sekcję 4** (1.12): WSL2; RAM: laptop 64 GB, komputer z RTX 3070 32 GB. Wariant „po poprawce” #32374 potrzebuje ok. 36 GB pamięci hosta, więc WSL2 na laptopie musi dostać więcej niż domyślną połowę RAM-u (`01`, sekcja 2, WSL2, krok 4: `memory=48GB`, `swap=32GB`). Na RTX 3070 (8 GB) ten test się nie zmieści, bo sam wynik ma 8,9 GB.

**Do decyzji:** łatki z `zmiany-do-zatwierdzenia/`; linia startowa w łatce testu (odstępstwo od sekcji 0.2); zatwierdzenie migawki sędziego (`--show`, potem `--approve`); start na laptopie według `00`.

**Wniosek.** Wiersze 39–41 to ta sama klasa co wiersz 32: werdykt z dowodu, który nie był przypisany do właściwego backendu, kodu wyjścia albo chwili. Wiersze 46–48 to ta klasa w narzędziach pomocniczych: sprawdzenie źródła, które mogło przeoczyć zmieniony typ, dwa czytniki, które mogły przeczytać to samo wejście różnie, i skrypty kontrolne kończące się sukcesem przy niezgodności. Wiersz 42 to zapis, który przy awarii niszczył poprzedni stan, a wiersze 43–45 i 49 to zdania i polecenia mniej dokładne niż kod. Żaden nie dotyczył dowodów: twierdzenia i definicje są bajt w bajt takie jak w v5 i przechodzą wszystkie sprawdzacze. Najbardziej niepewne zostaje to, jak moje skrypty czytają prawdziwe logi z karty. Tego żaden sztuczny log nie rozstrzygnie; rozstrzygnie pierwsze uruchomienie.

## 11. Recenzja v6 (1.12, wieczór)

Powód: recenzja v6 (pakiety `review-bundle-krok1.md` i `review-bundle-nvfp4.md`). Wynik recenzji: bez błędów krytycznych. Zalecenie: koniec utwardzania skryptów kroku 1 do pierwszych logów z karty i bez paczki v7. Stosuję się do tego: zmiany tej rundy są tylko w `00`, `04` i w tym notatniku, jako łatka na v6.

**Sprawdzone w kodzie (przypięty commit):**

- **Warunek dla `ids_dst`: racja.** `col_low + j` liczy się w `int` przed indeksowaniem (`mmq.cuh:1122`, 1210, 1440), więc potrzeba `N + J − 1 ≤ 2^31`. Dla skali `j` dodaje arytmetyka wskaźnika i wystarcza `N ≤ 2^31`. Do tego (moje): domyślne `col_low = jt*J` i `col_low + J` (1093–1094) liczą się w `int` także w MoE, gdzie `jt < ⌈N/J⌉ + ne02`; tam potrzeba `N + (ne02 + 1)·J ≤ 2^31`. Opis: `04`, sekcja 2.
- **Zapas niezainicjalizowany: racja.** Kwantyzacja zapisuje skale tylko dla istniejących kolumn, `mm_ids_helper` zapisuje tylko `ids_dst` na pozycjach `[0, N)`, a pula nie zeruje pamięci (`04`, sekcja 3b).
- **`NaN` przez `tmp_fixup`: nie dociera do wyniku.** Kernel korekty czyta z `tmp_fixup` wszystkie `J` kolumn, ale do `dst` pisze tylko `j < j_sup` (`mmq.cuh:1376–1380`, 1419–1423, 1456–1460; `04`, sekcja 3c). `initcheck` prawdopodobnie zgłosi odczyty zapasu; to zgodne z kodem.
- **`tile_spec`:** dla niepustych kafelków `0 ≤ col_low < col_high ≤ N`, pod warunkiem, że identyfikatory ekspertów leżą w `[0, ne02)`; kod tego nie sprawdza (`04`, sekcja 3a).
- **`00`:**
    - krok 5: podpowłoka z `trap` i znacznikami czasu. Sprawdzone na atrapach `nvidia-smi` i `test-backend-ops` (zwykły bieg, nieudany pomiar, Ctrl+C w trakcie): telemetria zawsze kończy się razem z blokiem;
    - krok 6: zrzut jednego kernela zamiast całej biblioteki (sprawdzony z CUDA 13.5, punkt niżej);
    - krok 3: opcjonalny `initcheck`.
- **`check_source.py` i separatory cyfr (`1'000`): racja**, `blank()` bierze apostrof za początek literału znakowego. W `mmq.cuh` takich liczb nie ma; zostawiam (test różnicowy jest zamrożony).

**Sprawdzone z narzędziami CUDA 13.5 w chmurze** (za Twoją zgodą; kompilacja bez karty). Plik `mmq-instance-nvfp4.cu` z przypiętego commitu skompilowałem dla `sm_120a` z flagami z `ggml-cuda/CMakeLists.txt` (bez `-lineinfo`, jak `build-perf`):

- Polecenia z kroku 6 działają na tej bibliotece po dwóch zmianach. `--list-text` wypisuje linie `SASS text section N : x-<nazwa>.sm_120a.elf.bin`; wzorzec znajduje 192 kernele NVFP4, a wybór pasuje do dokładnie jednego. `--function` wymaga nazwy zakodowanej i zawęża SASS (1,2 MB zamiast 138 MB dla całego pliku). PTX jednak nie zawęża (256 funkcji z 256), więc PTX jednego kernela wycina teraz `awk` (pierwsza zmiana). Druga: nazwy rozkodowuje `c++filt` z binutils, który jest zawsze razem z `g++`; `cu++filt` z toolkitu nie dał się tu sprawdzić, bo pakiet z PyPI zawiera tylko nagłówek.
- W kodzie maszynowym kernela `mul_mat_q<(ggml_type)40, 128, false, (ggml_prec)40, false, false>` jest 256 instrukcji `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`: MMA na FP4 z blokowymi skalami UE4M3. To pierwszy fakt dla projektu 2.
- Pamięć `nvcc` (dotąd „nie mierzyłem” w `01`): trzy ciężkie pliki brały w szczycie od 0,65 do 1,09 GiB na proces, a kompilowały się od 47 do 125 s na 2 rdzeniach. `-j 8` to więc rząd kilku GiB. Wpisane w `01`.

**Czego nie sprawdziłem:** całej budowy backendu CUDA i tego, czy `initcheck` działa w WSL2. Żadne polecenie nie było uruchomione na karcie.

**Wniosek.** Recenzja v6 nie znalazła błędu w narzędziach, tylko lukę w specyfikacji następnego kroku (warunek dla `ids_dst`). Przy sprawdzaniu jej lektura kodu dała jeszcze jeden warunek (domyślne `col_low` w MoE). To argument za tym, żeby przesłanki twierdzenia ustalał model w Lean, a nie lista w dokumencie.

## 12. Stan upstream i koszt treningu: wnioski dla projektu (4–5.12)

**Stan upstream 4.12** (master 117 commitów za przypiętym commitem; zgłoszenia szukane przez API GitHuba, wyszukiwanie niewyczerpujące):

- K1 bez zmian: `mmq.cuh:504`, 566 i 576 jak na przypiętym commicie. Zgłoszenia nie znalazłem. Ten sam rodzaj błędu w MMF ma otwarty PR #32175.
- `test-backend-ops` nadal alokuje tensory przypadku we wspólnym buforze (`ggml_backend_alloc_ctx_tensors`). Propozycji osobnej alokacji nie znalazłem. Otwarty PR #26167 to inny sanitizer: wyścigi w harmonogramie backendów, `GGML_SCHED_SANITIZE=1`. W jego recenzji ggerganov chce, żeby dało się dodawać kolejne sanitizery.
- Nowe zgłoszenie #33687 (4.12): modele MoE padają z „invalid argument” w `ggml_cuda_mul_mat_q`, zaraz po `mm_ids_helper`, na sm_86 i sm_89 z CUDA 13.1 w b12974. b12919 działa, CUDA 12.9 działa, sm_120 działa. RTX 3070 to sm_86. Przypięty commit (b12867) jest starszy niż b12919.
- #32610 (scalony 2.12): MMQ dla małej liczby wierszy także dla NVFP4. Nad NVFP4 w MMQ ktoś aktywnie pracuje; przed projektem 2 trzeba to uwzględnić.
- Opcje wkładu, do decyzji: (1) #33687 na 3070: odtworzenie, bisekcja, sanitizer; (2) osobna alokacja w `test-backend-ops`, najpierw jako zgłoszenie; (3) K1 z testem na karcie.

**Koszt treningu.** Powód: wpis z 4.12, że większość modeli Claude wydanych w 2026 roku trenowano poniżej 1e26 FLOP, i szacunek kosztu z innego wpisu (157 mln dolarów, 76% na RL). Przeliczyłem: wynik zgadza się przy 5 PFLOPS FP8 na kartę GB300; przy BF16 wychodzi ok. 313 mln. Zastrzeżenia: 1e26 to górna granica dla „większości” modeli, MFU i podział 60/40 to założenia autora, a koszt jednego końcowego przebiegu to nie koszt zrobienia modelu.

Wnioski dla projektu:

- W tym modelu kosztów najdroższe jest RL, bo autor przyjął dla niego MFU 7,5%; rozumiem, że z powodu generowania odpowiedzi. Podwojenie tego MFU do 15% obniża całość o 38%. Generowanie małymi porcjami to ten sam reżim co nasze pomiary przy małym n.
- Krok 5 z `00` mierzy tę wielkość na laptopie. Przy `n = 1` przypadki NVFP4 i Q4_K czytają tyle samo bajtów wag (33 030 144 B, 4,5 bita na wagę w obu formatach), więc różnica czasu to różnica kerneli, nie formatu. Sposób liczenia jest w `00`, krok 5.
- FP4 przyspiesza dekodowanie głównie mniejszą liczbą bajtów: 4,5 bita na wagę wobec 8,5 dla Q8_0.
- Argument do wpisu na blogu: błąd kernela inferencji użytego do generowania danych w RL nie psuje jednej odpowiedzi, tylko po cichu dane treningowe. Stąd wartość granic udowodnionych dla buforów takich jak `src1_scale`.

**Wniosek.** Najdroższa część tego rachunku to ten sam reżim, w którym działa projekt, tylko w skali laptopa. Pierwszą liczbą, która to pokaże, będzie przepustowość przy `n = 1` z kroku 5.

## 13. Zabezpieczenia na wzór rltraffic (5.12)

**Skąd.** Przejrzałem `.claude/` w rltraffic (commit `1c0b2602`, 30.11): pięciu agentów, pięć komend, strażnik `scripts/claude_guard.sh` uruchamiany po każdym poleceniu i edycji oraz hook `commit-msg`. Hook powstał, bo zasadę o stopkach w commitach złamano tam 25 razy, gdy sesja dostała sprzeczną instrukcję i rozstrzygnęła ją po cichu. Sesja w chmurze, w której to piszę, też dostała instrukcję dopisywania `Co-Authored-By` i `Claude-Session`. Decyzja (opcja A): najpierw zabezpieczenia; agenci `llama-cartographer` i `reviewer` po logach z kroków 1–4; skille tylko dla procedur sprawdzonych raz ręcznie. Koordynatora z rltraffic nie przenosimy, bo tę rolę pełnią właściciel, rozmowa w projekcie i ten notatnik.

**Co dodaje `zmiany-do-zatwierdzenia/zabezpieczenia.patch`:**

- `githooks/commit-msg` odrzuca `Co-Authored-By` i `Claude-Session`.
- `githooks/pre-commit` z `githooks/lean_tokens.py` odrzuca commit, w którym zatwierdzane pliki `lean/` mają tokeny z reguły 1 sędziego. Lista i lekser są skopiowane bez zmian ze `scan_tokens.py`. Bramką jest commit, a nie każda edycja (tak proponowałem w rozmowie), bo szkic z `sorry` w trakcie pracy jest normalny.
- `.claude/hooks/guard.sh` (PostToolUse) czyta `git status` po każdym poleceniu i edycji. Zgłasza zmiany w `harness/`, `docs/dokument-wstepny.md`, `integration/LLAMA_CPP_COMMIT`, `.claude/settings.json`, `.claude/hooks/` i `githooks/` oraz zmienione, przeniesione albo usunięte zatwierdzone pliki w `results/`.
- `.claude/hooks/session-start.sh` (SessionStart) podaje stan karty, `nvcc`, przypięty commit i klon, `git status` oraz to, czy hooki gita są włączone.
- `.claude/settings.json`: `deny` dla edycji ustawień, hooków i `githooks/`, dla `--no-verify` i zmiany `core.hooksPath`; `ask` dla `harness/`, `docs/dokument-wstepny.md` i `integration/LLAMA_CPP_COMMIT`.

**Sprawdzenie, w chmurze.** `.claude/hooks/selftest.sh`: 53 przypadki w tymczasowym repo. Każdy przypadek odmowy sprawdza też jej powód, nie tylko kod wyjścia: pierwsza wersja testu zaliczała „odmowę”, która była pustym commitem, bo brakowało katalogu. 11 mutacji hooków (m.in. strażnik bez `harness/`, skaner bez usuwania komentarzy, hook czytający kopię roboczą zamiast indeksu): test wykrywa każdą. Łatka stosuje się sama i z dwiema pozostałymi w każdej kolejności, a ten sam zestaw łatek daje identyczne drzewo. Logi: `zmiany-do-zatwierdzenia/wyniki-zabezpieczenia/`.

**Ograniczenia.** Reguły Bash nie są granicą bezpieczeństwa (`git -c core.hooksPath=… commit` je omija); każdy commit i tak wymaga zgody właściciela. Strażnik widzi tylko to, co widzi git, więc nie zmiany w ignorowanym `.claude/settings.local.json` (tam działa tylko reguła `deny`). Dopóki zmiana w chronionej ścieżce nie jest zatwierdzona, strażnik powtarza zgłoszenie po każdym poleceniu. Powtórzenie kroków 5 i 6 z `00` po zatwierdzeniu ich wyników zostanie zgłoszone jako nadpisanie, bo `00` używa stałych nazw, a `results/README.md` zaleca nazwy z datą.

**Środowisko laptopa (5.12, z terminala; potwierdzi `hw/collect_env.sh`).** WSL ma 47 GiB pamięci, 16 GiB swapu i 16 rdzeni. Wersje pakietów (git 2.53, Boost 1.90, apt 3) wskazują na Ubuntu 26.04. Tam `cuda-toolkit` z repozytorium Ubuntu to 13.1, więc CUDA instalujemy jako `cuda-toolkit-13-5` z repozytorium NVIDII `ubuntu2604`. Conda włącza się sama (`(base)`) i do pracy w repo trzeba ją wyłączyć, żeby nie podmieniała narzędzi. Przy pustym systemie zajęte jest 13 GiB, w tym 11 GiB „shared”, a `/dev/shm` jest pusty i procesy biorą ok. 1 GB. Do wyjaśnienia przed odtworzeniem #32374, które potrzebuje ok. 36 GB.
