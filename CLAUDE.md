# lean-gpu-lab

Repozytorium badawcze o niskopoziomowej optymalizacji i weryfikacji kerneli GPU NVIDIA do lokalnej inferencji modeli open-weight, z dowodami w Lean 4. Główny cel praktyczny: lepsze wsparcie konsumenckiego Blackwella (RTX 50, sm_120). Wyniki mają trafiać jako poprawki i zgłoszenia do projektów, których ludzie już używają (llama.cpp, vLLM).

Pełny opis projektu: `docs/dokument-wstepny.md` (wersja 0.5). Przed pracą nad Projektem 1 przeczytaj jego sekcję 0, a przy innych decyzjach odpowiednie sekcje. Dokument zmieniamy tylko na moją prośbę; rozbieżności między nim a kodem zgłaszaj.

## Bieżący cel: Projekt 1

Weryfikacja granic pamięci w kernelach CUDA llama.cpp: ścieżka MMQ, w tym natywne FP4 na sm_120.

1. Odtworzyć znane błędy (#32374, #33136) na karcie i jako kontrprzykłady w Lean.
2. Udowodnić w Lean poprawność wersji naprawionych.
3. Szukać nowych przypadków: model w Lean wskazuje kształty, `compute-sanitizer` sprawdza je na karcie. Błędy przychodzą rodzinami, więc po każdej znanej poprawce sprawdzaj kernele pokrewne (sekcja 0.7 dokumentu).
4. Wnosić wyniki do llama.cpp: przypadki testowe, zgłoszenia błędów, poprawki.

Commity, przypadki testowe i polecenia są w sekcji 0.2 dokumentu.

## Sprzęt

- RTX 5080 Laptop (Lenovo): Blackwell sm_120, 16 GB VRAM. Główna maszyna.
- RTX 3070 (komputer stacjonarny): Ampere sm_86, 8 GB VRAM. Punkt odniesienia; wyniki z niego mogę przynosić ręcznie.

Na początku sesji sprawdź `nvidia-smi`, żeby wiedzieć, na której maszynie pracujemy.

## Granice (nienegocjowalne)

- Nie modyfikujemy firmware'u, VBIOS-u ani sterownika.
- Nie obchodzimy zabezpieczeń ani blokad producenta, w tym limitów rdzeni tensorowych.
- Nie zapisujemy do rejestrów GPU poza oficjalnym API.
- Przestrzegamy licencji.

Narzędzia open source i eksperymentalne badanie nieudokumentowanych zachowań sprzętu są dozwolone. Jeśli zadanie zbliża się do którejś granicy, zatrzymaj się i zapytaj.

## Zasady pracy

1. Poprawność przed szybkością. Każdy wynik ma być powtarzalny: zapisuj commit llama.cpp, wersje CUDA i sterownika oraz flagi kompilacji.
2. Lean: dowody tylko na trzech standardowych aksjomatach (`propext`, `Classical.choice`, `Quot.sound`), bez `sorry` i `native_decide`. Sprawdzaj to przez `#print axioms`. `lake build` musi przechodzić bez błędów.
3. Model w Lean sprawdzamy testami różnicowymi względem prawdziwego kodu C++.
4. Fakty sprawdzaj w kodzie i źródłach. Jeśli czegoś nie wiesz albo coś jest już naprawione lub znane, powiedz to wprost.
5. Małe kroki: po każdym kroku pokaż wynik i zaproponuj następny. Przed dużymi decyzjami pokaż 2–3 opcje z zaletami i wadami.
6. Ze mną rozmawiaj po polsku. Kod, komentarze, commity i teksty publiczne pisz po angielsku.
7. Nie instaluj pakietów systemowych, sterowników ani CUDA bez pytania.
8. Długie zadania (kompilacja, sanitizer) uruchamiaj w tle, a logi zapisuj w `results/`.
9. `harness/` to sędzia (testy i pomiary). Zmieniaj go tylko na moją wyraźną prośbę.

## llama.cpp

- Klon w `external/llama.cpp` (ignorowany przez git tego repo). Przypięty commit zapisuj w `integration/LLAMA_CPP_COMMIT`.
- Build do sanitizera (w `external/llama.cpp`):
  - `cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_DEBUG=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release`
  - `cmake --build build --target test-backend-ops -j`
  - `GGML_CUDA_DEBUG` dodaje `-lineinfo`, a CMake sam zamienia 120 na 120a (instrukcje FP4). Do pomiarów wydajności używaj osobnego buildu bez `GGML_CUDA_DEBUG`.
- Sanitizer: `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID`. Pula debug przydziela pamięć co do bajta, więc memcheck widzi nawet małe przekroczenia. Pod sanitizerem testy są bardzo wolne; zawężaj je opcjami `-o` (operacja) i `-p` (wzorzec).

## Wkład do llama.cpp (zasady z `external/llama.cpp/AGENTS.md`)

- Zanim przygotujesz zgłoszenie albo PR, przeczytaj sekcję 0.7 dokumentu: wzorzec przyjmowanych poprawek (przyczyna, minimalna zmiana, dowody przed i po). Nowy test dodawaj tylko wtedy, gdy pokrywa ścieżkę, której nie sprawdza żaden istniejący test.
- Pytaj mnie przed każdym `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create` i `gh issue comment`.
- W commitach używaj `Assisted-by: Claude Code`, nigdy `Co-Authored-By`.
- Teksty publiczne (PR, zgłoszenia, komentarze) kończ stopką `_Written with Claude Code_`. Rubrykę o użyciu AI w szablonie PR wypełniaj zgodnie z prawdą.
- Przed pracą sprawdź, czy ktoś już się tym nie zajmuje (otwarte PR i zgłoszenia).
- Nie wysyłaj wielu PR w krótkim czasie i nie otwieraj PR z drobnymi poprawkami.
- Każdą zmianę wysyłaną upstream muszę rozumieć: przed wysłaniem wyjaśnij mi ją i pokaż wyniki testów.

## Struktura repo

Zgodna z sekcją 10 dokumentu. Projekt 1: model i dowody w `lean/Bounds/MMQ/`, skrypty testów i sanitizera w `harness/`, łatki dla llama.cpp w `integration/`, logi i wyniki w `results/`.

## Polecenia

Gdy ustalimy polecenia budowy i testów (Lean, llama.cpp, skrypty), dopisz je tutaj krótko.

Stan na 1.12.2026. Polecenia Lean są sprawdzone (Lean 4.36.0). Polecenia wymagające karty nie były jeszcze uruchomione na sprzęcie.

- Zabezpieczenia gita (włącza je właściciel w swoim terminalu, raz po sklonowaniu: `git config core.hooksPath githooks`): `githooks/commit-msg` odrzuca stopki `Co-Authored-By` i `Claude-Session`; `githooks/pre-commit` odrzuca commit, w którym pliki `lean/` mają `sorry`, `native_decide`, `axiom` albo inny skrót z reguły 1 sędziego (szkic z `sorry` w trakcie pracy jest w porządku, bramką jest commit). Test wszystkich hooków: `.claude/hooks/selftest.sh`.
- Hooki Claude Code (`.claude/settings.json`): na start sesji `.claude/hooks/session-start.sh` podaje stan karty, `nvcc`, przypięty commit i `git status`; po każdym poleceniu i edycji `.claude/hooks/guard.sh` zgłasza zmiany w `harness/`, `docs/dokument-wstepny.md`, `integration/LLAMA_CPP_COMMIT`, `.claude/settings.json`, `.claude/hooks/`, `githooks/` i w zatwierdzonych plikach `results/` (wyniki tylko dopisujemy). `.claude/settings*.json`, `.claude/hooks/` i `githooks/` sesja nie zmienia wcale, zmiany idą jako łatki do `zmiany-do-zatwierdzenia/`; `harness/`, `docs/dokument-wstepny.md` i `integration/LLAMA_CPP_COMMIT` tylko na prośbę właściciela, po pytaniu o zgodę.
- Lean (w `lean/`): `lake build` (ostrzeżenia są błędami, na końcu bramka aksjomatów), potem `lake env leanchecker Bounds` (jądro sprawdza wszystko jeszcze raz). Nowy moduł dopisz do importów w `lean/Bounds.lean`.
- Niezależne sprawdzenie dowodów (dwa sprawdzacze spoza jądra Lean, z toolchainu): `lean/README.md`; automatycznie robi to sędzia z `propozycje-do-harness/lean-judge/` (poza repo, czeka na Twoją decyzję).
- `bv_decide` tylko do szukania kontrprzykładów: w plikach `*Search.lean`, pod `#guard_msgs` z tekstem `error: The prover found a counterexample`, nigdy przez `fail_if_success`. Dowody przez `omega`, `decide` i lematy.
- Wersje środowiska: `hw/collect_env.sh` (tylko odczyt; zapisuje też zmienne `GGML_*`/`CUDA_*` i opcje CMake buildu).
- Budowa llama.cpp: `cmake --build <katalog> --target test-backend-ops -j 8`. Samo `-j` (jak w sekcji „llama.cpp” wyżej) uruchamia `make` bez limitu zadań; w WSL2 może zabraknąć pamięci. Propozycja zmiany tamtej sekcji: `zmiany-do-zatwierdzenia/claude-md.patch` (obok repo).
- Odtworzenie #32374: `JOBS=8 integration/repro-32374/repro.sh pre|fix|both`; log w `results/repro-32374/`, kod 0 tylko przy wyniku zgodnym z oczekiwaniem, `DRY=1` bez karty.
- `test-backend-ops -o MUL_MAT_ID` dopasowuje dokładną nazwę i pomija m.in. `MUL_MAT_ID_W4A4`, `_W4A8`, `_PREC_*`; wszystkie warianty: `-o 'MUL_MAT_ID.*'`.
- Pomiar wydajności: `test-backend-ops perf -b CUDA0 -o MUL_MAT -p 'type_a=nvfp4'` na buildzie bez `GGML_CUDA_DEBUG`; tryb `perf` ma własny zestaw przypadków (NVFP4 tylko w `MUL_MAT`). Przez cały pomiar telemetria `nvidia-smi … -l 1` w tle (`00`, krok 5).
- Mathlib: `lake exe cache get` dopiero wtedy, gdy plik zaimportuje Mathlib. Lean i Mathlib zmieniamy razem (`lean-toolchain`, `rev` w `lakefile.toml`, `lake update`).
- Opis kroków: `docs/projekt1/`, kolejność pierwszych uruchomień na karcie: `docs/projekt1/00-pierwsze-uruchomienie.md`.
