# Projekt 1, krok 1: środowisko

Stan na 1.12.2026. Notatka robocza po polsku, jak `dokument-wstepny.md`.

**Co jest sprawdzone, a co nie.** Część o Lean jest sprawdzona: projekt z `lean/` buduje się na Lean 4.36.0. Polecenia `cmake` i opcje `test-backend-ops` są odczytane z kodu llama.cpp na przypiętym commicie. Budowy z CUDA, sanitizera i niczego, co wymaga karty, nie uruchamiałem: sesja, w której powstał ten plik, nie miała GPU. Wersje i ograniczenia narzędzi NVIDII pochodzą z dokumentacji (źródła na końcu).

## 1. Wybór systemu na laptopie z RTX 5080

Laptop ma dziś Windows. Są trzy drogi.

| | A. Natywny Linux | B. WSL2 na obecnym Windowsie | C. Natywny Windows |
|---|---|---|---|
| Czas do startu | najdłuższy: instalacja systemu i sterownika | najkrótszy | średni: Visual Studio Build Tools, CMake |
| Skrypty z tego repo (`bash`) | działają | działają | nieprzetestowane; trzeba Git Bash albo ręcznych poleceń |
| compute-sanitizer | wspierany | wspierany od przewodnika „CUDA on WSL” 13.5 (do 13.4 włącznie: „Preview Support”); bez zrzutów pamięci (coredump) wg znanych ograniczeń sanitizera | wspierany |
| Pamięć hosta | cała | limit maszyny wirtualnej, domyślnie ok. połowy RAM; ustawiany w `.wslconfig` | cała |
| `nvidia-smi` | pełny | część zapytań niedostępna (np. wykorzystanie GPU, lista procesów) | pełny |
| Późniejsze pomiary (M1, M2, H4: moc, zegary, temperatura) | tak | odradzam: niepełny `nvidia-smi`, warstwa wirtualizacji | tak |

Uwagi:

- `START.md` (plik z paczki startowej, nie ma go w repo) podaje, że compute-sanitizer ma w WSL2 wsparcie „preview”. Dla toolkitu 13.4 i starszych to prawda: przewodniki „CUDA on WSL” do wersji 13.4 włącznie (sprawdziłem 13.1, 13.2, 13.3 i 13.4 z 15.09.2026) podają toolkit i narzędzia deweloperskie jako „Preview Support”. Dopiero przewodnik 13.5 (2.11.2026) podaje je, w tym Compute Sanitizer, jako wspierane. Dlatego w WSL2 instaluj toolkit 13.5.
- W WSL2 instaluje się tylko sterownik w Windowsie. W dystrybucji linuksowej nie wolno instalować pakietów sterownika (`cuda-drivers`, `nvidia-open`), bo nadpisują sterownik udostępniany z Windowsa.

**Propozycja:** zacząć od B, bo Projekt 1 (sanitizer, odtworzenie błędu, Lean) nie potrzebuje pomiarów mocy ani zegarów. Przed M1 i tak będzie potrzebny system natywny (A albo C), bo pomiarom z WSL2 trudno byłoby ufać. Jeśli sanitizer na RTX 50 w WSL2 będzie sprawiał kłopoty, przejście na A jest też drogą awaryjną. To Twoja decyzja; reszta pliku opisuje wszystkie trzy warianty.

## 2. Sterownik i CUDA Toolkit

Wymagania:

- sm_120 wymaga CUDA Toolkit 12.8 lub nowszego (komentarz w `ggml/src/ggml-cuda/CMakeLists.txt`). RTX 3070 (sm_86, Ampere) działa z każdą z tych wersji. Przewodnik „CUDA on WSL” 13.5 podaje, że toolkit 13.x obsługuje architektury od Turinga wzwyż, więc obie karty są objęte.
- Sterownik. Informacje o wydaniu podają, że aplikacje zbudowane toolkitem 13.x działają na sterownikach 580 i nowszych (zgodność wersji pobocznych). Każdemu wydaniu odpowiada też gałąź sterownika: 13.2 to R595, 13.3 to R610, 13.4 to R615, 13.5 to R620. Na Windows od CUDA 13.1 sterownik nie jest dołączany do toolkitu.
- compute-sanitizer jest częścią toolkitu. W 2025 i 2026 dostał poprawki dla Blackwella: wersja 2026.3 naprawia awarie na Blackwellu, a wcześniejsze usuwały fałszywe alarmy racecheck związane z synchronizacją warpów. Dlatego proponuję najnowszy toolkit 13.x, a nie 12.8. Dokumentacja nie podaje, z którym toolkitem przyszła która wersja sanitizera, więc po instalacji sprawdź `compute-sanitizer --version`.
- Znany fałszywy alarm z listy „Known Issues”: przy sterowniku 615.00–615.70 (Linux) albo 616.65 (Windows) i programie zbudowanym toolkitem starszym niż 13.4 sanitizer może zgłaszać `CUDA API Error: Fabric handle support is dependent on IMEX channels`.

Zgodnie z zasadą 7 z `CLAUDE.md` niczego tu nie instaluję. Poniżej jest to, co trzeba zrobić ręcznie.

### Linux (A)

1. Sterownik NVIDIA z repozytorium dystrybucji albo NVIDII: najlepiej z gałęzi odpowiadającej toolkitowi (dla 13.5 to R620), co najmniej 580. Sprawdzenie: `nvidia-smi`.
2. Toolkit z repozytorium sieciowego NVIDII. Kroki dodania repozytorium (pakiet `cuda-keyring`) dla Twojej dystrybucji generuje strona pobierania CUDA. Potem:

   ```bash
   sudo apt install cuda-toolkit        # sam toolkit; pakiet "cuda" i "cuda-drivers" pomiń, jeśli sterownik już jest
   ```

   Konkretną wersję wybiera się pakietem `cuda-toolkit-13-X`.
3. Ścieżki (dopisz do `~/.bashrc`):

   ```bash
   export PATH=/usr/local/cuda/bin:$PATH
   export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
   ```

4. Narzędzia budowania: `sudo apt install build-essential cmake ninja-build git`.

### WSL2 (B)

1. Windows 11 i najnowszy sterownik GeForce w Windowsie. `wsl.exe --update`.
2. W Ubuntu w WSL: repozytorium NVIDII dla zwykłego Ubuntu (osobne repozytorium `wsl-ubuntu` jest wycofane i nie ma wersji 13.4 i nowszych), potem `sudo apt install cuda-toolkit`. Żadnych pakietów sterownika.
3. `nvidia-smi` leży w `/usr/lib/wsl/lib/`; dodaj ten katalog do `PATH`, jeśli polecenie nie jest widoczne.
4. Pamięć. Domyślnie maszyna WSL2 dostaje ok. połowy RAM Windowsa. Odtworzenie #32374 w wersji naprawionej potrzebuje ok. 36 GB pamięci hosta (krok 3), więc w `%UserProfile%\.wslconfig` ustaw np.:

   ```ini
   [wsl2]
   memory=48GB
   swap=32GB
   ```

   Wartości dobierz do RAM laptopa (suma `memory` i `swap` co najmniej 40 GB), potem `wsl --shutdown`.
5. Repo trzymaj w systemie plików Linuksa (`~/...`), nie w `/mnt/c/...`.
6. Ścieżki i narzędzia budowania jak w wariancie A (punkty 3 i 4).

### Windows (C)

1. Visual Studio 2022 Build Tools z obciążeniem „Programowanie aplikacji klasycznych w C++”, CMake, Git for Windows.
2. Sterownik GeForce (co najmniej 580, najlepiej z gałęzi odpowiadającej toolkitowi), potem instalator CUDA Toolkit 13.x. Sterownik instaluje się osobno.
3. compute-sanitizer: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.X\bin\compute-sanitizer.bat`.
4. Polecenia z tego katalogu trzeba przepisać: zmienne ustawia się przez `$env:GGML_CUDA_POOL_DEBUG=1` (PowerShell), a plik wykonywalny leży w `build\bin\Release\test-backend-ops.exe`.
5. W Panelu sterowania NVIDIA ustaw „CUDA – Sysmem Fallback Policy” na „Prefer No Sysmem Fallback”. Inaczej sterownik po wyczerpaniu VRAM przenosi dane do pamięci systemowej zamiast zgłosić brak pamięci, co zaciemnia testy na granicy 16 GB.

## 3. llama.cpp

Przypięty commit jest w `integration/LLAMA_CPP_COMMIT`: `0f72a8695adfe759481a4e2f46b440e71fd255f2` (tag `b12867`, 30.11.2026). Zawiera obie poprawki, od których zaczynamy (#32374 i #33136).

```bash
# w katalogu repo
git clone https://github.com/ggml-org/llama.cpp external/llama.cpp
git -C external/llama.cpp checkout "$(grep -v '^#' integration/LLAMA_CPP_COMMIT | head -n 1)"
```

Build do sanitizera, RTX 5080 Laptop (sm_120):

```bash
cd external/llama.cpp
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_DEBUG=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-backend-ops -j 8
```

- CMake zamienia `120` na `120a` i wypisuje to: `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`. Wariant `a` jest potrzebny dla instrukcji FP4.
- `GGML_CUDA_DEBUG=ON` dodaje do `nvcc` flagę `-lineinfo` (sanitizer pokazuje wtedy plik i linię) i włącza kilka dodatkowych komunikatów o fuzji węzłów. Do pomiarów wydajności będzie osobny katalog budowania bez tej opcji.
- Backend CUDA kompiluje się długo (dużo instancji szablonów). Całego nie budowałem. W chmurze (CUDA 13.5, tylko `sm_120a`, 2 rdzenie, flagi jak w `ggml-cuda/CMakeLists.txt`) pojedyncze ciężkie pliki kompilowały się od 47 do 125 s: `mmq-instance-q4_k.cu`, `mmq-instance-nvfp4.cu` i `fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_4.cu`.
- Liczbę zadań podawaj jawnie. Samo `-j` przy domyślnym generatorze (Unix Makefiles) przekazuje do `make` gołe `-j`, czyli bez limitu (sprawdzone na CMake 3.28), a backend CUDA ma ponad 100 plików `.cu` (76 w `ggml/src/ggml-cuda/` i instancje szablonów). W WSL2, gdzie maszyna wirtualna ma domyślnie połowę RAM, może wtedy zabraknąć pamięci. Te same trzy pliki brały w szczycie od 0,65 do 1,09 GiB na proces `nvcc` (z `-lineinfo` dla NVFP4: 0,88 GiB); innych plików nie mierzyłem. `-j 8` to więc rząd kilku GiB. Zacznij od `-j 8` i patrz na `free -h`.

RTX 3070 (sm_86): to samo z `-DCMAKE_CUDA_ARCHITECTURES=86`.

Windows (C): te same opcje `cmake -B build ...`, potem `cmake --build build --config Release --target test-backend-ops -j 8`.

Szybki test, że build działa (bez sanitizera):

```bash
./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID -p 'type_a=nvfp4'
```

Na przypiętym commicie ten filtr wybiera 76 przypadków. Oczekiwany koniec wyjścia: `76/76 tests passed` i `Backend CUDA0: OK`; liczba może być mniejsza, jeśli backend któregoś przypadku nie obsługuje. Dla porównania: ten sam zestaw na samym backendzie CPU (porównanie z implementacją wzorcową CPU) przechodzi u mnie w ok. 2 s. Na RTX 3070 te same przypadki idą ścieżką bez natywnego FP4.

## 4. Lean 4 i Mathlib

Instalacja `elan` (menedżer wersji Lean), oficjalne polecenia:

```bash
# Linux, WSL2
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
source $HOME/.elan/env
```

```bat
:: Windows, wiersz polecenia
curl -O --location https://elan.lean-lang.org/elan-init.ps1
powershell -ExecutionPolicy Bypass -f elan-init.ps1
del elan-init.ps1
```

Budowa projektu:

```bash
cd lean
lake build
```

- Przy pierwszym uruchomieniu `elan` pobiera Lean 4.36.0 (z `lean/lean-toolchain`), a `lake` klonuje Mathlib `v4.36.0` i jego zależności do `lean/.lake/packages` (ok. 200 MB). Samego Mathlib nie buduje, bo żaden plik go jeszcze nie importuje.
- Oczekiwany koniec wyjścia: linia `axiom gate: <N> files of Bounds imported, <M> declarations checked, standard axioms only` i `Build completed successfully`. Liczby zmieniają się z każdą zmianą biblioteki, dlatego ich tu nie podaję.
- Potem `lake env leanchecker Bounds` (kilka sekund): jądro Lean sprawdza jeszcze raz każdą deklarację ze skompilowanych plików. Poprawny wynik to brak wyjścia i kod 0. Odrzucona deklaracja daje kod 1 i komunikat. U mnie to narzędzie raz na kilkadziesiąt uruchomień zakończyło się błędem segmentacji (kod 139), a powtórzenie przechodziło; taki kod to awaria narzędzia, nie werdykt.
- `leanchecker` używa tego samego jądra co Lean. Toolchain 4.36.0 dla Linuksa zawiera też dwa sprawdzacze z osobnym kodem: `nanoda_bin` (w Ruście) i `con-leche` (według jego opisu akceptacja ma dowód, że wyklucza dowód `False`; tego dowodu nie sprawdzałem). Jak ich użyć: `lean/README.md`. Czy są w wydaniu dla Windows, nie sprawdzałem.
- Gdy pierwszy plik zaimportuje Mathlib, najpierw `lake exe cache get` (gotowe pliki `.olean`, kilka GB). Tego polecenia nie mogłem tu sprawdzić: serwer z pamięcią podręczną był niedostępny z mojej sesji.
- Edytor: VS Code z rozszerzeniem „Lean 4” pokazuje cele i kontrprzykłady `bv_decide` na żywo. Nie jest wymagany.

## 5. Zapis środowiska

```bash
hw/collect_env.sh | tee hw/env-$(hostname)-$(date +%Y%m%d).txt
```

Skrypt tylko czyta: system, RAM i swap, `nvidia-smi`, `nvcc`, `compute-sanitizer`, kompilatory, Lean, commit llama.cpp. Na Windows bez WSL podaj ręcznie wynik `nvidia-smi`, `nvcc --version`, `compute-sanitizer --version`, `cmake --version` i ilość RAM.

## 6. Co odesłać po tym kroku

1. Który wariant systemu wybierasz (A, B czy C).
2. Wynik `hw/collect_env.sh` z laptopa.
3. Koniec wyjścia `lake build` i kod wyjścia `lake env leanchecker Bounds`.
4. Koniec wyjścia szybkiego testu z punktu 3 (liczba testów, `OK` albo błąd).

## Źródła

- CUDA on WSL User Guide (13.5): https://docs.nvidia.com/cuda/wsl-user-guide
- Compute Sanitizer, release notes i znane ograniczenia: https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html
- CUDA Toolkit, release notes (wymagane wersje sterownika): https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
- CUDA Installation Guide for Linux: https://docs.nvidia.com/cuda/cuda-installation-guide-linux
- Położenie `compute-sanitizer` w toolkicie (prezentacja NVIDII): https://www.vi-hps.org/cms/upload/material/tw41/Nsight_Compute-sanitizer.pdf
- elan: https://github.com/leanprover/elan
- Ustawienia WSL (`.wslconfig`): https://learn.microsoft.com/windows/wsl/wsl-config
- Sysmem Fallback Policy (forum NVIDII): https://forums.developer.nvidia.com/t/cudamalloc-with-sysmem-fallback/347791
- llama.cpp, budowanie z CUDA: `external/llama.cpp/docs/build.md`
