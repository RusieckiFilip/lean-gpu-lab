# Projekt 1, krok 3: odtworzenie #32374 na karcie

Stan na 1.12.2026. Notatka robocza po polsku.

**Co jest sprawdzone, a co nie.** Commity, różnice w kodzie i przypadek testowy są odczytane z historii llama.cpp. Skrypt `integration/repro-32374/repro.sh` przeszedł u mnie w trybie `DRY=1` (bez karty): worktree, podmiana pliku testów, łatka, kompilacja i filtr wybierający dokładnie jeden przypadek. Samego testu na GPU nie uruchomiłem. Wymagania pamięciowe wynikają z lektury kodu testu, nie z pomiaru.

## 1. Co odtwarzamy

Przed commitem `d4f5c260` (#32374, 19.11.2026) kernel `mul_mat_q` i korekta stream-k liczyły przesunięcie kafelka wyniku w 32-bitowym `int`:

```cpp
int offset_dst = wt*stride_sample_dst + zt*stride_channel_dst + jt*J*stride_col_dst;
```

Poprawka zmienia cztery takie linie w `ggml/src/ggml-cuda/mmq.cuh` na `int64_t` z rzutowaniem każdego składnika i dodaje wyłączony (`#if 0`) przypadek testowy:

```cpp
test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));
```

Wynik ma 248320 wierszy i 8960 kolumn, czyli 2 224 947 200 elementów (8,9 GB), więcej niż 2^31.

| | Commit |
|---|---|
| poprawka | `d4f5c26049774bb786276eb517f1e6b070d28ff4` |
| przed poprawką (rodzic) | `08c252e221759e0f69e80f0450b295c92d2344e1` |

Pliki `tests/test-backend-ops.cpp` w obu commitach różnią się tylko tym dodanym przypadkiem. Zgodnie z sekcją 0.2 dokumentu w obu wariantach używamy pliku testów z commita poprawki, z tym jednym przypadkiem wyjętym spod `#if 0` (`integration/repro-32374/enable-test-case.patch`).

Łatka robi jeszcze jedną rzecz, której sekcja 0.2 nie przewiduje: dodaje do pliku testów jedną linię, która tuż przed obliczeniem wypisuje na stderr `repro-32374: computing MUL_MAT(...) on CUDA0`. Bez niej po awarii kernela log nie zawiera żadnego dowodu, że badany przypadek w ogóle wystartował (punkt 4). Sama treść testu się nie zmienia.

## 2. Co przewiduje model w Lean

Z `lean/Bounds/MMQ/DstOffset.lean`, przestrzeń nazw `Case32374`:

- Kafelek kolumn przepełnia 32 bity wtedy i tylko wtedy, gdy zaczyna się za kolumną 8648 (`col_threshold`). To zgadza się z komentarzem przy teście.
- Przy szerokości kafelka `J = 128` jest 70 kafelków kolumn i przepełniają się dokładnie dwa ostatnie, kolumny 8704–8959 (`overflow32_iff`).
- Dla każdej z 16 szerokości `J = 8, 16, …, 128` ostatni kafelek się przepełnia (`overflow32_last_tile_all_J`), więc błąd nie zależy od tego, którą szerokość wybierze karta.
- Dla kafelka 68 arytmetyka z zawijaniem daje przesunięcie −2 133 590 016 elementów zamiast 2 161 377 280 (`wrapped_value`, `fixed_value`). To wynik modelu z zawijaniem, nie adres zapisu: gdyby kod kernela zawijał tak samo, pisałby ok. 8,5 GB przed początkiem bufora wyniku. W C++ przepełnienie liczby ze znakiem jest zachowaniem niezdefiniowanym, więc gdzie kernel naprawdę pisze, zależy od kodu wygenerowanego przez `nvcc` (następny akapit).

Twierdzenia mówią, że w starym wyrażeniu występuje przepełnienie liczby ze znakiem. W C++ to zachowanie niezdefiniowane: kompilator może wygenerować kod, który zawija, ale nie musi. Dlatego trzy wyniki wariantu „przed” są możliwe: błąd dostępu do pamięci, błędny wynik albo (przy innym toolkicie niż u autora poprawki) poprawny wynik. Każdy z nich jest informacją; trzeci też warto zapisać.

## 3. Wymagania

- **VRAM:** sam wynik to 8,9 GB, więc tylko RTX 5080 Laptop. RTX 3070 (8 GB) odpada.
- **Pamięć hosta, wariant „po poprawce”: ok. 36 GB w szczycie.** `test-backend-ops` porównuje wynik z backendem CPU i trzyma naraz: wynik CPU (8,9 GB), dwie kopie jako `float` (2 × 8,9 GB) i jedną surową kopię podczas konwersji (8,9 GB). Dokument (sekcja 0.2) wspomina tylko o 8,9 GB wyniku. W komentarzach przy wyłączonych testach upstream podaje „about 45 GB peak memory” przy przypadku F32 o tym samym rozmiarze wyniku, dodanym w #30072 dla backendu Metal, i „about 36 GB peak memory” przy przypadku CUDA dodanym w #33044. Różnicę 45 do 36 tłumaczę sobie tak (nie sprawdzałem): na Macu pamięć jest wspólna, więc wynik GPU też leży w RAM i dochodzi piąta kopia.
- **Pamięć hosta, wariant „przed”:** jeśli kernel kończy się błędem dostępu, test przerywa się przed porównaniem i tyle pamięci nie potrzebuje. Jeśli nie, potrzebuje tyle samo.
- Jeśli RAM + swap to mniej niż 40 GB: dodać plik wymiany (Linux), podnieść `memory` i `swap` w `.wslconfig` (WSL2) albo zacząć od samego wariantu „przed”. Skrypt ostrzega, gdy pamięci jest za mało.

## 4. Uruchomienie

Bez sanitizera, jak w sekcji 0.2 dokumentu. Nie wiem, ile ten kształt trwałby pod sanitizerem. Z katalogu repo:

```bash
DRY=1 integration/repro-32374/repro.sh both   # opcjonalnie: sprawdzenie łatki i filtru, bez karty
integration/repro-32374/repro.sh pre          # commit przed poprawką
integration/repro-32374/repro.sh fix          # commit poprawki
```

Skrypt dla każdego wariantu tworzy worktree w `external/llama.cpp-wt/32374-<wariant>`, przygotowuje plik testów, buduje `test-backend-ops` z `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120` i uruchamia jeden przypadek. Log trafia do `results/repro-32374/` razem z wynikiem `hw/collect_env.sh`. Główny klon w `external/llama.cpp` zostaje na przypiętym commicie.

Przed budową skrypt sprawdza dwie rzeczy i przerywa, gdy się nie zgadzają: worktree nie ma lokalnych zmian poza plikiem testów, a wszystkie cztery miejsca `offset_dst` w `mmq.cuh` mają wyrażenie 32-bitowe (wariant „przed”) albo 64-bitowe (wariant „po”). Plik testów podmienia tylko wtedy, gdy jest taki jak w commicie albo taki, jaki skrypt przygotował przy wcześniejszym uruchomieniu. Każdą inną zmianę uznaje za ręczną: zostawia ją i przerywa. Oba warianty różnią się tylko commitem poprawki, więc wynik „przed nie przechodzi, po przechodzi” wskazuje na ten commit.

`test-backend-ops` wypisuje nazwę przypadku dopiero po jego wykonaniu, więc po przerwaniu programu nazwy w logu nie ma. Dlatego werdykt opiera się na trzech dowodach:

1. Przed testem skrypt uruchamia `test-backend-ops support` z tym samym filtrem (w tym trybie nie działa żaden kernel). Ten przebieg musi skończyć się kodem 0 i wypisać dokładnie jeden przypadek, ten, jako obsługiwany w bloku `CUDA0`.
2. Linia startowa z łatki: `repro-32374: computing MUL_MAT(...) on CUDA0`. Idzie na stderr, tak jak komunikat o błędzie CUDA, więc kolejność tych dwóch linii w logu jest kolejnością zdarzeń. Standardowe wyjście jest buforowane (log jest plikiem) i może trafić do logu później.
3. Linie wyniku, „tests passed” i `Backend CUDA0: OK` liczą się tylko w bloku `CUDA0` (od linii `Backend <i>/<n>: CUDA0` do następnej takiej linii). Takie linie innego backendu dają `INCONCLUSIVE`.

Błąd dostępu do pamięci liczy się jako odtworzenie tylko wtedy, gdy stoi w logu po linii startowej tego przypadku na `CUDA0`, log ma nagłówek i opis urządzenia `CUDA0`, a nie ma żadnej linii wyniku ani „tests passed”.

Na końcu skrypt wypisuje werdykt odczytany z logu i zwraca kod 0 tylko wtedy, gdy każdy wariant skończył się zgodnie z oczekiwaniem. Samo niepowodzenie nie wystarcza. Werdykt `INCONCLUSIVE`, a nie „odtworzono”, dają: `FAIL` bez komunikatu o różnicy wartości (np. gdy zabrakło pamięci hosta na kopię wyniku dla CPU), brak pamięci, brak urządzenia, brak linii wyniku, `OK` przy niezerowym kodzie wyjścia albo bez linii `1/1 tests passed` i `Backend CUDA0: OK`, tryb `support` z kodem innym niż 0 albo z innym wynikiem niż jeden obsługiwany przypadek, brak linii startowej, błąd dostępu do pamięci, którego log nie wiąże z przypadkiem, wyniki innego backendu oraz backend inny niż CUDA.

To samo ręcznie (wariant „przed”), żeby było widać każdy krok:

```bash
cd external/llama.cpp
git worktree add --detach ../llama.cpp-wt/32374-pre 08c252e221759e0f69e80f0450b295c92d2344e1
cd ../llama.cpp-wt/32374-pre
git show d4f5c26049774bb786276eb517f1e6b070d28ff4:tests/test-backend-ops.cpp > tests/test-backend-ops.cpp
git apply ../../../integration/repro-32374/enable-test-case.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-backend-ops -j 8
./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT -p 'm=248320,n=8960'
```

Filtr `-p 'm=248320,n=8960'` wybiera dokładnie jeden przypadek:

```
MUL_MAT(type_a=q8_0,type_b=f32,m=248320,n=8960,k=32,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0)
```

## 5. Oczekiwany wynik

| Wariant | Oczekiwany wynik | Źródło oczekiwania |
|---|---|---|
| przed | przerwanie z `CUDA error: an illegal memory access was encountered` albo `FAIL` z `ERR = … > …` | komunikat commita `d4f5c260` opisuje taki błąd w `llama-perplexity`; opis PR mówi o przypadku testowym tylko tyle, że nie przechodzi na masterze, bez podania objawu |
| po | `MUL_MAT(...): OK` i `1/1 tests passed` | opis PR: przypadek przechodzi z poprawką |

Opis PR podaje, że test potrzebuje „about 9 GB”. To rozmiar samego wyniku; oszacowanie pamięci hosta z punktu 3 jest moje i niezmierzone.

Jako odtworzenie liczy się tylko błąd dostępu do pamięci albo `FAIL` z komunikatem o różnicy wartości (`ERR = …`, `NaN`, `inf`, `sentinel mismatch`). `FAIL` z innego powodu niczego nie potwierdza.

Po błędzie dostępu do pamięci kontekst CUDA procesu jest nieużywalny; to normalne. Kolejne uruchomienie startuje z nowym kontekstem.

## 6. Co odesłać po tym kroku

1. Oba logi z `results/repro-32374/` (albo ich końcówki od linii `== test-backend-ops ==`).
2. Czy przy wariancie „po” system sięgał po swap i ile trwał test.
3. Jeśli wariant „przed” przeszedł bez błędu: wersję toolkitu z logu. To byłby sygnał, że nowszy `nvcc` generuje dla starego wyrażenia inny kod.

## 7. Dalej

- To samo dla #33136 (poprawka `2a8bf0f593472159d8805e9c2a6efb482634db05`, rodzic `e7ec6361dc3c57ca6ffb773c750daaa90196b1c5`): przypadek `MUL_MAT_ID_W4A4` z `n=17`, pod `compute-sanitizer` z `GGML_CUDA_POOL_DEBUG=1`, tylko na sm_12x. Ten przypadek nie jest pod `#if 0`, więc wystarczy plik testów z commita poprawki. Polecenie dla jednego przypadku jest w `02-przeglad-sanitizerem.md`, punkt 5.
- Test różnicowy modelu względem kodu C++ jest przygotowany jako propozycja poza repo (`propozycje-do-harness/`), bo `harness/` zmieniasz Ty.
