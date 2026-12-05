# Projekt 1: pierwsze uruchomienie na karcie (lista)

Stan na 1.12.2026. Kolejność kroków na RTX 5080 Laptop i to, co odesłać. Szczegóły są w `01`–`03`. Niczego z tej listy nie uruchomiłem na karcie.

**Wszystkie polecenia uruchamiaj z katalogu głównego repo** (tam, gdzie leży `CLAUDE.md`), w powłoce z `set -o pipefail`. Bez tej opcji polecenie z `| tee` kończy się kodem 0 nawet wtedy, gdy program przed `tee` nie istnieje albo padł.

```bash
cd ~/lean-gpu-lab        # albo tam, gdzie rozpakowałeś repo
set -o pipefail
mkdir -p results/perf
```

1. **Środowisko i RAM** (`01`, punkt 5): `hw/collect_env.sh | tee hw/env-$(hostname)-$(date +%Y%m%d).txt`. W wyniku sprawdź: Linux albo WSL2, RAM i swap, sterownik, `nvcc`, `compute-sanitizer`, `compute_cap` 12.0. Gdy RAM + swap to mniej niż 40 GB, w kroku 4 zacznij od samego wariantu „przed” (`03`, punkt 3).

2. **Dwa buildy przypiętego llama.cpp** (`01`, punkt 3): `build` do sanitizera i `build-perf` bez `GGML_CUDA_DEBUG` do pomiarów. Liczbę zadań podawaj jawnie (`01`, punkt 3).

    ```bash
    cmake -S external/llama.cpp -B external/llama.cpp/build -DGGML_CUDA=ON -DGGML_CUDA_DEBUG=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
    cmake --build external/llama.cpp/build --target test-backend-ops -j 8
    cmake -S external/llama.cpp -B external/llama.cpp/build-perf -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
    cmake --build external/llama.cpp/build-perf --target test-backend-ops -j 8
    ```

    Na przypiętym commicie CMake sam zamienia `120` na `120a` (`ggml/src/ggml-cuda/CMakeLists.txt`, linie 88–105). Sprawdź w wyjściu `cmake` linię `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a`. `CMakeCache.txt`, a więc i `collect_env.sh`, nadal pokaże `120`: zamiana dotyczy zmiennej w skrypcie, nie wpisu w cache.

3. **Próbka pod sanitizerem** (`02`, punkt 3.2): `sanitize.sh none`, potem `sanitize.sh memcheck` na 81 przypadkach NVFP4. To pierwsze uruchomienie `sanitize.sh` na prawdziwym wyjściu. Jeśli werdykt to `INCONCLUSIVE`, odeślij log, a dopasuję skrypt do rzeczywistego formatu.

    Opcjonalnie, po `memcheck`: jeden przebieg `initcheck` na przypadku z #33136 (`02`, punkt 5). `sanitize.sh` tego narzędzia nie obsługuje, więc polecenie jest bezpośrednie:

    ```bash
    mkdir -p results/sanitizer
    GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool initcheck \
        external/llama.cpp/build/bin/test-backend-ops -b CUDA0 \
        -o 'MUL_MAT_ID_W4A4(type_a=nvfp4,type_b=f32,n_mats=4,n_used=4,b=0,m=32,n=17,k=1024,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' \
        2>&1 | tee results/sanitizer/initcheck-mul_mat_id_w4a4.log
    ```

    Z `GGML_CUDA_POOL_DEBUG=1` każda alokacja z puli to świeże `cudaMalloc`, więc zapas `J_best − 1` w `src1_scale` i `ids_dst` oraz zapas skwantowanego `src1` nie są niczym zapisane (`04`, sekcja 3b). Kernel czyta je bez warunku i odrzuca (`04`, sekcja 3c). Spodziewam się więc raportów o odczycie niezainicjalizowanej pamięci w `mul_mat_q` i `mul_mat_q_stream_k_fixup`: to zgodne z kodem, nie błąd. Błąd to `FAIL` testu albo raport przy zapisie lub w innym kernelu. Nie wiem, czy `initcheck` działa w WSL2. Odeślij wynik testu, pierwszy raport i ostatnie linie logu.

4. **#32374** (`03`): `JOBS=8 integration/repro-32374/repro.sh pre`, potem `fix`.

5. **Linia bazowa wydajności** (nowe). Tryb `perf` używa osobnego zestawu przypadków. Dla NVFP4 ma tylko `MUL_MAT` 4096 × 14336 z `n` = 1, 2, 3, 4, 5, 8 i 512 (MMQ dotyczy dużego `n`). `MUL_MAT_ID` z NVFP4 w tym zestawie nie ma. W laptopie zegary zmieniają się w trakcie biegu (temperatura, limit mocy), więc telemetria idzie w tle przez cały pomiar, co sekundę. W WSL2 część pól `nvidia-smi` może być niedostępna (`01`).

    ```bash
    tbo=external/llama.cpp/build-perf/bin/test-backend-ops
    test -x "$tbo" || echo "brak $tbo: najpierw krok 2"
    (
      set -o pipefail
      # telemetria kończy się razem z tym blokiem, także po Ctrl+C albo błędzie
      trap 'kill "$tele" 2>/dev/null' EXIT
      trap 'mark "przerwane"; exit 130' INT TERM
      nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu \
                 --format=csv -l 1 > results/perf/telemetry.csv &
      tele=$!
      mark() { echo "$(date '+%Y/%m/%d %H:%M:%S %z') $*" >> results/perf/phases.txt; }
      run() {  # run <nazwa> <argumenty test-backend-ops>
        local name="$1"; shift
        mark "start $name"
        "$tbo" perf -b CUDA0 "$@" | tee "results/perf/$name.txt"
        local status=$?
        mark "end   $name (exit $status)"
      }
      sleep 2; mark "pierwsza linia telemetrii: $(sed -n 2p results/perf/telemetry.csv)"
      run mul_mat-nvfp4   -o MUL_MAT    -p 'type_a=nvfp4'
      run mul_mat-q4_K    -o MUL_MAT    -p 'type_a=q4_K'
      run mul_mat_id-q4_K -o MUL_MAT_ID -p 'type_a=q4_K'
    )
    ```

    Blok w nawiasach to podpowłoka: `trap` na `EXIT` zabija telemetrię, gdy blok się kończy, a `INT` przerywa cały blok, nie tylko bieżący pomiar. Bez tego `nvidia-smi` działałoby dalej, bo proces w tle podpowłoki ignoruje Ctrl+C. `phases.txt` ma znaczniki początku i końca każdego pomiaru w tym samym formacie co kolumna `timestamp` z `nvidia-smi` (`RRRR/MM/DD gg:mm:ss`), w czasie lokalnym ze strefą. Pierwszy znacznik zawiera pierwszą linię telemetrii, więc widać, czy oba zegary pokazują to samo.

    Zapisz też tryb zasilania i to, czy laptop był podłączony do prądu.

    Jak czytać wynik: w przypadkach `m = 4096, k = 14336` kernel czyta w każdym przebiegu 33 030 144 B wag, tyle samo dla NVFP4 i Q4_K, bo oba formaty mają 4,5 bita na wagę (`block_nvfp4`: 36 B na 64 wagi, `block_q4_K`: 144 B na 256; `ggml-common.h`). Przy `n = 1` miarą jest przepustowość: 33,03 MB podzielone przez `us/run`, w porównaniu ze szczytową przepustowością pamięci karty. Przy `n = 512` miarą jest `TFLOPS` z wyniku w porównaniu z gęstym szczytem FP4 karty. Jedna kolumna wyniku to 2·m·k = 117,44 MFLOP. Szczyty karty sprawdzimy w dokumentacji NVIDII przy analizie. Gdy będzie plik modelu GGUF z NVFP4: `cmake --build external/llama.cpp/build-perf --target llama-bench -j 8`, potem `external/llama.cpp/build-perf/bin/llama-bench -m <model.gguf>` przy tej samej telemetrii w tle.

6. **Kod maszynowy kerneli NVFP4** (nowe). W `ggml.h` `GGML_TYPE_NVFP4` ma wartość 40.

    Cała biblioteka ma setki instancji szablonów, więc zrzut idzie w dwóch etapach: najpierw lista nazw funkcji z kodem maszynowym, potem kod jednego kernela NVFP4.

    ```bash
    lib="$(find external/llama.cpp/build-perf -name 'libggml-cuda.so*' -type f | head -n 1)"
    test -n "$lib" || echo "brak libggml-cuda.so w build-perf"
    cuobjdump --list-elf "$lib"                                      # oczekuję sm_120a
    cuobjdump --list-text "$lib" > results/perf/text-functions.txt
    grep -oE '[A-Za-z0-9_$]*mul_mat_qIL9ggml_type40E[A-Za-z0-9_]*' results/perf/text-functions.txt | sort -u > results/perf/nvfp4-mmq-symbols.txt
    c++filt < results/perf/nvfp4-mmq-symbols.txt > results/perf/nvfp4-mmq-kernels.txt
    wc -l < results/perf/nvfp4-mmq-symbols.txt                       # 0: wzorzec nie pasuje
    sym="$(grep 'Li128ELb0EL9ggml_prec40ELb0ELb0EE' results/perf/nvfp4-mmq-symbols.txt | head -n 1)"
    test -n "$sym" || sym="$(head -n 1 results/perf/nvfp4-mmq-symbols.txt)"
    echo "$sym" | c++filt
    cuobjdump --dump-sass --function "$sym" "$lib" > results/perf/sass-nvfp4-mmq.txt
    cuobjdump --dump-ptx "$lib" | awk -v s="$sym" 'index($0, ".entry " s "(") {on=1} on {print} on && /^}/ {exit}' > results/perf/ptx-nvfp4-mmq.txt
    ls -l results/perf/sass-nvfp4-mmq.txt results/perf/ptx-nvfp4-mmq.txt
    ```

    Sprawdzone w chmurze z narzędziami CUDA 13.5, bez karty, na tym samym pliku instancji NVFP4 z przypiętego commitu, skompilowanym jak w `build-perf` dla `sm_120a`:
    - `--list-text` wypisuje linie `SASS text section N : x-<nazwa>.sm_120a.elf.bin`. Wzorzec znajduje 192 kernele NVFP4, a wybór pasuje do dokładnie jednego: `mul_mat_q<(ggml_type)40, 128, false, (ggml_prec)40, false, false>` (`J = 128`, bez ścieżki zapasowej, z 4-bitowym `src1`, bez fuzji).
    - `--function` wymaga nazwy zakodowanej i zawęża SASS do tego kernela (ok. 7,8 tys. linii, 1,2 MB). Przy plikach ELF bez tej funkcji wypisuje ostrzeżenie `Function listed in --function ... not found`; to normalne.
    - PTX `--function` nie zawęża, dlatego `awk` wycina jedną funkcję z pełnego wyjścia (ok. 4,5 tys. linii).
    - Dla porównania: sam ten jeden plik instancji daje 138 MB SASS i 18 MB PTX.

    `--dump-sass` potrzebuje `nvdisasm`, który jest w toolkicie. `c++filt` jest w binutils, razem z `g++`. Którego `J` używa pomiar z kroku 5, nie wiem; nazwy wszystkich wariantów są w `nvfp4-mmq-kernels.txt`. Jeśli `nvfp4-mmq-symbols.txt` jest pusty, odeślij `head -50 results/perf/text-functions.txt`. PTX jest w bibliotece, bo `120a` bez przyrostka `-real` daje kod maszynowy i PTX.

**Co odesłać:** plik z kroku 1; linię `Replacing 120 ...` z `cmake`; końcówki logów z kroków 3 i 4 (od `== output ==` albo `== test-backend-ops ==`) z czasami; jeśli był `initcheck`: wynik testu, pierwszy raport i koniec logu; katalog `results/perf/` (`telemetry.csv`, `phases.txt`, wyniki pomiarów, `nvfp4-mmq-kernels.txt`, `sass-nvfp4-mmq.txt` i `ptx-nvfp4-mmq.txt`), bez `text-functions.txt`, jeśli jest duży.
