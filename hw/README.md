# hw

Hardware profiles: specification and measurements, one file per machine and date.

`collect_env.sh` prints the driver, CUDA, compute-sanitizer, compiler and Lean versions and the llama.cpp commit. It only reads. Store its output next to every result:

```sh
hw/collect_env.sh > hw/env-$(hostname)-$(date +%Y%m%d).txt
```
