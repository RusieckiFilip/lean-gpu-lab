# Projekt 1, krok 2: pierwszy przegląd sanitizerem

Stan na 1.12.2026. Notatka robocza po polsku.

**Co jest sprawdzone, a co nie.** Opcje `test-backend-ops`, nazwy operacji i liczby przypadków są policzone na przypiętym commicie llama.cpp (`0f72a869`, tag `b12867`) buildem bez CUDA. Opcje i format raportu compute-sanitizer pochodzą z dokumentacji NVIDII. Żadnego z poniższych poleceń nie uruchomiłem pod sanitizerem, bo nie miałem karty. Czasów nie znam; niżej jest sposób, żeby je zmierzyć na małej próbce.

## 1. Co i czym sprawdzamy

- **`GGML_CUDA_POOL_DEBUG=1`** podmienia pulę pamięci backendu CUDA na pulę debugową: każda alokacja ma dokładnie żądany rozmiar i jest zwalniana przy oddaniu (`ggml_cuda_pool_debug` w `ggml-cuda.cu`). Wartość jest czytana przez `atoi`, więc działa `1`, a `true` nie. Zwykłe pule tego nie gwarantują: pula VMM wycina bufory z jednego zarezerwowanego obszaru, a starsza pula ponownie używa buforów większych niż żądane. Odczyt tuż za końcem bufora mieści się wtedy w istniejącej alokacji i memcheck go nie zgłosi.
- **`compute-sanitizer --tool memcheck`** zgłasza dostęp poza alokacją i dostęp źle wyrównany, z nazwą kernela, wątkiem, blokiem i adresem.
- Build musi mieć `-DGGML_CUDA_DEBUG=ON` (krok 1). Dzięki `-lineinfo` raport podaje plik i linię.

Czego ta metoda nie wykryje:

- odczytu, który mieści się w alokacji (np. w zapasie na końcu bufora); tak było w #32067, gdzie pomogła dopiero instrumentacja w kernelu,
- dostępu za końcem tensora, który trafia w sąsiedni tensor tego samego przypadku. Pula debugowa dotyczy tylko buforów tymczasowych z puli. Same tensory przypadku (`src0`, `src1`, `dst`) `test-backend-ops` umieszcza w jednym buforze (`ggml_backend_alloc_ctx_tensors`), a tensory kwantyzowane dostają celowy zapas na końcu wiersza (`[TAG_ALLOC_SIZE_EXPAND]` w `ggml-cuda.cu`). Memcheck zgłosi dopiero wyjście poza cały bufor,
- dostępu poza zakresem w zarezerwowanej pamięci współdzielonej (ograniczenie memcheck z dokumentacji),
- kształtów, których nie ma w testach. Od tego jest model w Lean.

## 2. Filtry `test-backend-ops`

- `-b CUDA0`: tylko ten backend.
- `-o <nazwa>`: dokładna nazwa operacji. **`-o MUL_MAT_ID` nie obejmuje wariantów** `MUL_MAT_ID_W4A4`, `MUL_MAT_ID_W4A8` i `MUL_MAT_ID_PREC_*`, a test dodany w #33136 nazywa się właśnie `MUL_MAT_ID_W4A4`.
- `-o '<regex>'`: wpis, który nie składa się z samych wielkich liter, cyfr i `_`, jest wyrażeniem regularnym szukanym w nazwie operacji. `-o 'MUL_MAT_ID.*'` obejmuje wszystkie warianty.
- `-o 'NAZWA(parametry)'`: wpis z nawiasem to jeden przypadek, dopasowywany dokładnie do całego napisu z wyjścia testu.
- `-p '<regex>'`: wyrażenie regularne szukane w parametrach przypadku.

Liczby przypadków na przypiętym commicie:

| Filtr | Przypadki |
|---|---|
| `-o 'MUL_MAT_ID.*' -p 'type_a=nvfp4'` | 81 (76 `MUL_MAT_ID`, 3 `_W4A4`, 2 `_W4A8`) |
| `-o 'MUL_MAT_ID.*' -p 'type_a=..fp4'` (NVFP4 i MXFP4) | 192 |
| `-o MUL_MAT_ID` | 1298 |
| `-o 'MUL_MAT_ID.*'` | 1365 |
| `-o 'MUL_MAT,MUL_MAT_[^I].*'` (MUL_MAT bez wariantów ID) | 3411 |
| `-o FLASH_ATTN_EXT` | 6003 |

Na Blackwellu typy NVFP4 i MXFP4 domyślnie idą natywną ścieżką FP4 (`ggml_cuda_mmq_get_prec_src1` w `mmq.cu`). Warianty `_W4A4` wymuszają ją jawnie, `_W4A8` wymuszają aktywacje 8-bitowe. Ścieżkę 8-bitową dla wszystkich testów można też wymusić zmienną `GGML_CUDA_MMQ_PREC=q8`.

## 3. Kolejność

Wszystkie polecenia z katalogu `external/llama.cpp`. Logi do `results/sanitizer/` w repo.

```bash
mkdir -p ../../results/sanitizer
log() { echo "../../results/sanitizer/$(date -u +%Y%m%dT%H%M%SZ)-$1.log"; }
```

**3.1. Bez sanitizera.** Najpierw cały zestaw musi przechodzić, inaczej nie odróżnimy błędu pamięci od zwykłej niezgodności. Przy okazji mamy czas odniesienia.

```bash
time ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' 2>&1 | tee "$(log plain-mul_mat_id)"
time ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' -p 'type_a=nvfp4' 2>&1 | tee "$(log plain-mul_mat_id-nvfp4)"
```

**3.2. Próbka pod memcheck: 81 przypadków NVFP4.**

```bash
time env GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck --destroy-on-device-error kernel \
    ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' -p 'type_a=nvfp4' 2>&1 | tee "$(log memcheck-mul_mat_id-nvfp4)"
```

Stosunek czasu z 3.2 do czasu drugiego polecenia z 3.1 to spowolnienie na tej karcie. Pomnożony przez czas pierwszego polecenia z 3.1 daje szacunek dla 3.3.

**3.3. Całe `MUL_MAT_ID.*` (1365 przypadków)**, to samo polecenie bez `-p`, w tle.

**3.4. Potem** `-o 'MUL_MAT,MUL_MAT_[^I].*'`, `-o FLASH_ATTN_EXT`, a na końcu te same zestawy z `--tool racecheck` i `--tool synccheck`. Te narzędzia sprawdzają wyścigi w pamięci współdzielonej i użycie barier, więc pula debugowa nie jest im potrzebna.

Opcje sanitizera:

- `--destroy-on-device-error kernel`: po błędzie dostępu kończy tylko ten kernel, a program działa dalej. Przy wartości `context` kontekst CUDA jest niszczony i `test-backend-ops` kończy się na pierwszym błędzie.
- `--print-limit N`: sanitizer przestaje wypisywać po N błędach (domyślnie 100; 0 znaczy bez limitu). Jeśli limit zostanie osiągnięty, zawęź zestaw i uruchom ponownie, bo dalsze błędy mogą dotyczyć innych testów.
- `--error-exitcode N`: kod wyjścia N, gdy program zakończył się poprawnie, ale sanitizer zgłosił błędy. Bez tej opcji kod wyjścia jest wtedy 0. Odczyt poza buforem zwykle nie zmienia wyniku testu, więc skrypt albo agent, który patrzy tylko na kod wyjścia, uznałby taki przebieg za czysty. Warto wybrać N inne niż 1, bo 1 zwraca sam `test-backend-ops`, gdy test nie przejdzie. Polecenia powyżej kończą się `tee`, więc ich kod wyjścia i tak pochodzi z `tee`: przy ręcznym uruchomieniu patrz na linię `ERROR SUMMARY`.

Skrypt `sanitize.sh` z propozycji ustawia `--error-exitcode 3` i sam czyta log. Werdykt „clean” daje tylko wtedy, gdy log zawiera oba dowody. Po stronie testów liczy się tylko blok żądanego backendu (od linii `Backend <i>/<n>: CUDA0` do następnej takiej linii): musi mieć opis urządzenia, jedną linię `N/N tests passed` z N > 0 i `Backend CUDA0: OK`, a żaden inny backend nie może mieć wyników. Po stronie sanitizera log musi mieć baner `COMPUTE-SANITIZER` i dokładnie jedną pełną linię podsumowania żądanego narzędzia z zerem błędów (`ERROR SUMMARY: 0 errors` dla memcheck i synccheck, `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` dla racecheck). Ucięta linia, druga linia albo podsumowanie innego narzędzia dają `INCONCLUSIVE`. Dla memcheck skrypt sprawdza też, czy build zawiera przełącznik puli debugowej. Gdy któregoś dowodu brakuje, werdykt to `INCONCLUSIVE` (kod 4), a nie „clean”. Te reguły są sprawdzone tylko na sztucznych logach zbudowanych z formatów z kodu `test-backend-ops` i z dokumentacji NVIDII, nie na prawdziwym wyjściu.

## 4. Ile to potrwa

Nie wiem. Dokumentacja NVIDII mówi tylko, że programy pod sanitizerem działają „dużo wolniej”, i ostrzega, że część uruchomień kerneli może przez to kończyć się błędem przekroczenia czasu. Taki błąd nie jest błędem pamięci. Autorzy poprawek z sekcji 0.7 dokumentu podają wyniki całych zestawów jednej operacji (359 testów NVFP4 w #33136, 3993 testy FLASH_ATTN_EXT w #30573). Z opisów nie wynika jednoznacznie, czy całe zestawy szły pod sanitizerem, a czasów nie ma. Stąd próbka w 3.2: 81 przypadków to 6% zestawu z 3.3.

## 5. Jak czytać raport

Sanitizer poprzedza swoje linie znakami `=========`. Błąd dostępu wygląda tak (schemat według przykładu z dokumentacji NVIDII, nie wynik z naszej karty):

```
========= Invalid __global__ read of size 4 bytes
=========     at <kernel>(<argumenty>)+0x<offset> in <plik>:<linia>
=========     by thread (x,y,z) in block (x,y,z)
=========     Address 0x<adres> is out of bounds
=========     and is <N> bytes after the nearest allocation at 0x<adres> of size <M> bytes
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: <funkcja hosta> ...
...
========= ERROR SUMMARY: <liczba> errors
```

- **`__global__` / `__shared__`**: rodzaj pamięci. Pula debugowa pomaga przy `__global__`.
- **`read` / `write`, `size`**: odczyt poza buforem zwykle nie zmienia wyniku testu (tak było w #33136), zapis może.
- **`at ... in plik:linia`**: nazwa instancji szablonu mówi, która to ścieżka, np. typ i szerokość kafelka w `mul_mat_q<typ, J, ...>`. Linia wskazuje dostęp.
- **`thread`, `block`**: który kafelek i który wątek. Błędy tylko w ostatnich blokach wskazują na brzeg (niepełny kafelek).
- **`<N> bytes after ... of size <M>`** (albo `before`, gdy adres leży przed alokacją; liczby są drukowane z przecinkami, np. `1,024`): najważniejsza linia. `M` identyfikuje bufor, bo pula debugowa alokuje dokładny rozmiar: np. `src1_scale` ma `4 × ne12 × n_expert_used` bajtów (od #33136 plus `4 × (J−1)`). `N` mówi, jak daleko za końcem: odczyt do `4 × (J−1)` bajtów za końcem to rodzina „brak zapasu J−1” z sekcji 0.7.
- **`Hardware exception`**: błąd zgłoszony przez sprzęt, bez dokładnego wątku i adresu.
- **`ERROR SUMMARY: 0 errors`** na końcu oznacza, że sanitizer nic nie zgłosił. To jest czysty przebieg tylko wtedy, gdy testy naprawdę się wykonały (`N/N tests passed`, N > 0) na buildzie z pulą debugową. Przy jednym błędzie linia brzmi `ERROR SUMMARY: 1 error`.
- racecheck kończy inną linią: `RACECHECK SUMMARY: <n> hazard(s) displayed (<e> errors, <w> warnings)`. Przykłady synccheck w dokumentacji nie pokazują żadnej linii podsumowania, więc nie wiem, co to narzędzie drukuje przy czystym przebiegu. `sanitize.sh` da wtedy `INCONCLUSIVE`; odeślij wtedy koniec logu, a dopasuję skrypt do rzeczywistego wyjścia.

**Przypisanie błędu do testu.** `test-backend-ops` wypisuje linię testu dopiero po jego wykonaniu, a przy zapisie przez potok buforuje końcówkę linii (`OK`). Blok błędu może więc stać w logu przed linią swojego testu albo w środku linii poprzedniego. Pewny sposób: uruchomić podejrzany przypadek osobno, kopiując cały jego napis z logu:

```bash
GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck --destroy-on-device-error kernel \
    ./build/bin/test-backend-ops -b CUDA0 \
    -o 'MUL_MAT_ID_W4A4(type_a=nvfp4,type_b=f32,n_mats=4,n_used=4,b=0,m=32,n=17,k=1024,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)'
```

To jest przypadek dodany w #33136. Na przypiętym commicie powinien być czysty.

## 6. Co odesłać po tym kroku

1. Czasy z 3.1 i 3.2.
2. Koniec logów z 3.1 (liczba testów, `OK` albo `FAIL`).
3. Z logu 3.2: linię `ERROR SUMMARY` i wszystkie bloki błędów, jeśli są. Jeśli sanitizer sam się wysypie albo zgłosi coś innego niż błąd dostępu, też to wklej.
4. Wynik `hw/collect_env.sh`.

Jeśli 3.2 jest czyste, następny jest krok 3.3 w tle i równolegle odtworzenie #32374 (`03-odtworzenie-32374.md`).

## Źródła

- Compute Sanitizer, podręcznik (opcje, typy błędów, przykłady): https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
- Compute Sanitizer, znane ograniczenia: https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html
- Pula debugowa: `external/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_pool_debug`), PR #31919
- Filtry testów: `external/llama.cpp/tests/test-backend-ops.cpp` (`usage`, `op_filter_entry_matches`)
