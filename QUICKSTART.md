# QUICKSTART: your first session on bwJupyter

This guide takes you through a first session of about 30 minutes. At the
end, you have your repository in bwJupyter and a GPU build of the runner.
You have also seen the checks of K1 fail with the empty skeleton, and you
have read the CSV rows.

Do the steps in their order. Each step gives its time.

Rules for the commands:

- Paste one command block at a time. The terminal of bwJupyter cuts a paste
  after about 500 bytes.
- Replace `sNN` with your student tag, for example `s07`.
- Each block works in a new terminal.

The [README](README.md) is the full student guide. This guide links to its
sections.

## Before the first session

1. You need a GitHub account. Give its name to the course team.
2. The course team gives you your student tag `sNN`. GitHub then sends you
   an invitation to your private repository `sagmal-kit/sagmal-ws2627-sNN`.
3. Accept the invitation before step 4.

## Step 1: Start the course profile with a GPU (3 min)

1. Open the link of the course profile. The link is on ILIAS.
2. Log in with your KIT account.
3. Select a server with a GPU if the start page asks for it.
4. Wait until JupyterLab opens.

The course profile has the compiler, CMake, Ninja, git, Kokkos and the graph
suite. Other profiles do not have these tools.

## Step 2: Open a terminal (1 min)

In JupyterLab, select **File > New > Terminal**. Then check the tools and
the graph suite:

```sh
cd ~/work
cmake --version
echo $SAGMAL_KOKKOS_CUDA_ROOT
ls /home/jovyan/work/__shared/suite/medium
```

The `echo` command shows a folder. The `ls` command shows five `.csrbin`
files and five `.ref` files. If the `echo` line is empty or `ls` finds no
folder, you are not in the course profile. Stop the server and start the
course profile.

Only the folder `~/work` (`/home/jovyan/work`) stays after a restart of the
server. You have 2 GB there. Keep all your files in `~/work`.

## Step 3: Make an SSH key for GitHub, one time (5 min)

Git needs an SSH key to read and write your private repository. Keep the key
in `~/work/.ssh`, because a restart deletes the usual folder `~/.ssh`.

1. Make the folder and the key:

   ```sh
   mkdir -p ~/work/.ssh
   chmod 700 ~/work/.ssh
   ssh-keygen -t ed25519 -f ~/work/.ssh/id_ed25519 -C "sagmal-bwjupyter"
   chmod 600 ~/work/.ssh/id_ed25519
   ```

   `ssh-keygen` asks for a passphrase. If you give one, git asks for it at
   each clone, pull and push.

2. Show the public key:

   ```sh
   cat ~/work/.ssh/id_ed25519.pub
   ```

3. Copy the line that the command shows. It starts with `ssh-ed25519`.
4. On GitHub, open in your private repository: **Settings > Deploy Keys > New SSH key**.
5. Paste the line into the field **Key**, and select **Add SSH key**.

Do this step only one time. In later sessions, the key is still in
`~/work/.ssh`.

## Step 4: Clone your repository (3 min)

1. Clone your repository into `~/work`. The variable `GIT_SSH_COMMAND` tells
   git to use your key:

   ```sh
   cd ~/work
   GIT_SSH_COMMAND="ssh -i /home/jovyan/work/.ssh/id_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=/home/jovyan/work/.ssh/known_hosts" \
     git clone git@github.com:sagmal-kit/sagmal-ws2627-sNN.git
   ```

   If git shows `Repository not found`, accept the invitation of step
   "Before the first session", or ask the course team.

2. At the first connection, ssh shows the key fingerprint of GitHub. Compare
   it with the fingerprints that GitHub publishes in its documentation
   ("GitHub's SSH key fingerprints"). Then type `yes`.

3. Tell git, in your repository, to use the same key in each later command:

   ```sh
   cd ~/work/sagmal-ws2627-sNN
   git config core.sshCommand "ssh -i /home/jovyan/work/.ssh/id_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=/home/jovyan/work/.ssh/known_hosts"
   ```

4. Set your name and the e-mail address of your GitHub account. Do not use
   `--global`, because a restart deletes the global git file:

   ```sh
   cd ~/work/sagmal-ws2627-sNN
   git config user.name "Your Name"
   git config user.email "your-address@example.org"
   ```

The repository contains `src/spmv.hpp`, `src/spgemm.hpp` and
`src/kernels.cpp`. README section 3 describes all files.

## Step 5: Build the GPU runner (3 min)

```sh
cd ~/work/sagmal-ws2627-sNN
cmake --preset gpu-release
cmake --build --preset gpu-release -j 4
```

The first `cmake --preset` downloads the framework from GitHub at the tag in
`CMakeLists.txt`. The build makes the program `build/gpu-release/runner`. It
takes about one minute.

Always give `-j 4`. Without it, the build can start too many compiler jobs
for the memory of the container.

## Step 6: Show the version and your variants (1 min)

```sh
cd ~/work/sagmal-ws2627-sNN
build/gpu-release/runner --version
build/gpu-release/runner --list
```

The output is similar to this:

```text
sagmal 0.2.0
commit <commit of the framework>
compiler GNU 12.4.0
build_type Release
kokkos 5.2.2
backends Serial OpenMP Cuda
schema 1
spmv main seq_and_kokkos
spgemm main seq_and_kokkos
```

The last two lines show your two kernels: the part, the variant name and
the forms.

If the runner stops with `error while loading shared libraries:
libcuda.so.1` or with `no GPU found`, your server has no GPU. Then go to
step 14.

## Step 7: Run the small K1 cases with the skeleton (3 min)

The skeleton calculates nothing, so the checks fail. This is correct. It
shows you the messages of the checks.

```sh
cd ~/work/sagmal-ws2627-sNN
build/gpu-release/runner --part spmv --mode seq \
  --case wide/plus-times --repetitions 1 > /dev/null
echo "exit code $?"
```

`> /dev/null` drops the CSV rows. The messages stay on the screen:

```text
[INFO] spmv main seq: 2 runs
[FAIL] spmv main seq wide/plus-times/none: K1.2: case wide/plus-times/none, row 0: expected 1524, calculated 0.5
[INFO] repeat: runner --part spmv --variant main --mode seq --case wide/plus-times/none --repetitions 1
...
Runs: 2 total, 0 passed, 2 failed, 0 skipped
```

Read the first `[FAIL]` line:

- `wide/plus-times/none` is the key of the case: the matrix `wide`, the
  semiring `plus-times` and no mask.
- `row 0: expected 1524, calculated 0.5` names the first wrong row. The
  value `0.5` means that your kernel did not write this row.
- The `[INFO] repeat:` line gives the options that run only this case.

The exit code is 1, because runs failed. README sections 6.5 and 6.6
describe the messages and the exit codes.

## Step 8: Open the files of the case (3 min)

The case files are in the framework sources of your build folder. Show the
matrix, the vector `x` and the expected result:

```sh
cd ~/work/sagmal-ws2627-sNN
C=build/gpu-release/_deps/sagmal-src/tests/data/cases/spmv/wide
cat $C/wide.mtx
cat $C/plus-times/x.txt
cat $C/plus-times/none.expected.txt
```

Now write the full result of your kernel into the folder `results`, and
compare it with the expected result:

```sh
cd ~/work/sagmal-ws2627-sNN
mkdir -p results
build/gpu-release/runner --part spmv --mode seq --repetitions 1 \
  --case wide/plus-times/none --result-dir results > /dev/null
C=build/gpu-release/_deps/sagmal-src/tests/data/cases/spmv/wide
diff $C/plus-times/none.expected.txt \
  results/spmv.main.seq.small.wide.plus-times.none.txt
```

`diff` shows each wrong row. Lines with `<` show the expected values. Lines
with `>` show the values of your kernel. The runner prints its `[FAIL]`
summary before the `diff` output. README section 7 describes the case files
and the result files.

## Step 9: Run K1 on a suite graph on the GPU (2 min)

```sh
cd ~/work/sagmal-ws2627-sNN
build/gpu-release/runner --part spmv --mode kokkos --backend Cuda \
  --graph /home/jovyan/work/__shared/suite/medium/roadNet-CA.csrbin \
  --case plus-times --repetitions 3 --csv k1.csv
```

This runs the two cases `plus-times/none` and `plus-times/random`, each
three times: 6 runs. The CSV rows go into the file `k1.csv`. The skeleton
fails again. On a graph, the message names the first wrong block of rows
and the seed, for example `block 0 (rows 0 to ...): expected block hash
..., calculated ...; seed 1`.

The `.ref` file next to the graph holds the expected results. The runner
finds it. If the runner prints `no GPU found`, your server has no GPU. Then
go to step 14. README section 8 describes the graph suite.

## Step 10: Read the CSV rows (2 min)

The CSV file has CRLF line ends. The Python module `csv` reads it directly:

```sh
cd ~/work/sagmal-ws2627-sNN
python3 - k1.csv <<'EOF'
import csv, sys
with open(sys.argv[1], newline="") as f:
    for r in csv.DictReader(f):
        print(r["device"], r["p_mask"], r["repetition"],
              r["status"], r["failure"], r["time_s"])
EOF
```

Each line shows the GPU (`NVIDIA L40S`), the mask, the repetition, the
status (`fail`), the failure (`wrong_result`) and the time in seconds.
README section 9 describes each column.

Use one CSV file for each part. The runner does not append `spgemm` rows to
a file with `spmv` rows.

## Step 11: Start your sequential K1 (3 min, then at home)

1. In the file browser of JupyterLab, open
   `work/sagmal-ws2627-sNN/src/spmv.hpp`.
2. Read the contract of K1 in README section 4.4.
3. Write the function `seq` below the timer line. Do not remove the timer
   line.
4. To start with the sequential form only, set
   `forms = sagmal::seq_only`. The form `kokkos` then gets `skip` rows.
   When you write the Kokkos form, set `forms = sagmal::seq_and_kokkos`
   again.
5. Build again and run all small K1 cases of the form `seq`:

   ```sh
   cd ~/work/sagmal-ws2627-sNN
   cmake --build --preset gpu-release -j 4
   build/gpu-release/runner --part spmv --mode seq \
     --repetitions 1 > /dev/null
   ```

When your `seq` is correct, the summary shows
`Runs: 95 total, 95 passed, 0 failed, 0 skipped`.

## Step 12: Commit and push (2 min)

Commit only your source files. `.gitignore` keeps `build/`, `results/` and
`k1.csv` out of git.

```sh
cd ~/work/sagmal-ws2627-sNN
git status
git add src
git commit -m "Start the sequential K1"
git push
```

After the push, the CI of your repository runs on GitHub (tab
**Actions**). It fails until K1 and K2 are done. README section 5.4
describes it.

## Step 13: Free the storage and stop the server (1 min)

Delete the files that you do not need, and look at your storage:

```sh
cd ~/work/sagmal-ws2627-sNN
rm -rf results k1.csv
du -sh --exclude=__shared ~/work
```

Then stop your server, so that the GPU is free for other users: select
**File > Hub Control Panel**, and then **Stop My Server**.

## Step 14: A session without a GPU (3 min)

Use this step when your server has no GPU. A `gpu-release` program does not
start without a GPU. Make a CPU build, and run the form `kokkos` on the CPU
threads with the backend `OpenMP`:

```sh
cd ~/work/sagmal-ws2627-sNN
cmake --preset host-release
cmake --build --preset host-release -j 4
build/host-release/runner --part spmv --mode kokkos \
  --backend OpenMP --case wide --repetitions 1 > /dev/null
```

The runner uses 8 threads by default, because the container has the CPU
time of 8 CPUs. Use `build/host-release/runner` in place of
`build/gpu-release/runner` in all steps above. In step 9, also use
`--backend OpenMP` in place of `--backend Cuda`. Then go back to step 7.

## Where to read next

- [README.md](README.md): the full student guide. Read section 4 (what you
  write) and section 5 (rules for your code) before you write a kernel.
- The task sheets on ILIAS: the tasks, the experiments and the deadlines.
- The comments in `src/spmv.hpp` and `src/spgemm.hpp`: the short contract of
  each function.
