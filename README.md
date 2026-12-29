<!-- markdownlint-disable-file MD033 MD041 -->
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="paperless-paddleocr" width="360">
  </picture>
</div>

A [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) provider for
[paperless-ngx](https://github.com/paperless-ngx/paperless-ngx), delivered as a parser plugin that replaces the built-in
Tesseract OCR pipeline. The plugin is a client of an official PaddleOCR server: it sends each page image to the server
and writes the text layer of the archive PDF and the content of the document from the answer.

paperless-ngx drives `ocrmypdf` as it does for its built-in parser, so the existing OCR configuration
(`PAPERLESS_OCR_MODE`, `PAPERLESS_OCR_OUTPUT_TYPE`, `PAPERLESS_OCR_DESKEW`, `PAPERLESS_OCR_ROTATE_PAGES`, …) keeps
working, and archive PDFs remain PDF/A.

> [!NOTE]
> Tested with paperless-ngx 3.0 and 3.6. Requires 3.0 or later with the parser plugin system (the
> `paperless_ngx.parsers` entry-point group). On older releases the entry point is not discovered and the plugin is
> silently inactive.

## Features

- Drop-in replacement for the built-in Tesseract OCR pipeline
- Honours the `PAPERLESS_OCR_*` settings (mode, output type, deskew, rotate, clean, pages, user args, …), of which the
  language setting selects no model and no server
- Two kinds of official PaddleOCR server: PaddleOCR-VL on an accelerator, or the general OCR pipeline on a CPU
- Three modes for a PaddleOCR-VL page, with exact line boxes in the text layer by default
- Document content stored as plain text or as the markdown of PaddleOCR-VL (`PAPERLESS_PADDLEOCR_CONTENT_FORMAT`)
- Several OCR pipeline servers for one document, such as one for each script, with the strategies `winner` and `merge`
- A header for a server behind an authenticating proxy (`PAPERLESS_PADDLEOCR_AUTH_HEADER`)
- Searchable PDF/A output, generated through ocrmypdf as with the built-in parser

## Servers

The plugin sends its requests to one of two kinds of official PaddleOCR server of release 3.8.0. The operator runs the
server and sets its pipeline there, and [`PAPERLESS_PADDLEOCR_SERVERS`](#paperless_paddleocr_servers) names it.

### PaddleOCR-VL

The PaddleOCR-VL API container (`paddlepaddle/paddleocr-vl`) runs the layout model PP-DocLayoutV4 and sends each region
of a page to a model server (`paddleocr-genai-vllm-server`), which runs the vision-language model PaddleOCR-VL-1.8. Both
containers need an accelerator. Upstream ships their images for NVIDIA GPUs and for other accelerators, and none for an
x64 CPU. In a test run on one NVIDIA RTX PRO 6000 Blackwell card, the two containers took 10.5 GB of GPU memory. The API
container answers `POST /layout-parsing` on port 8080.

Upstream guide: the
[PaddleOCR-VL usage tutorial](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.8.0/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md),
section "4. Service Deployment".

[`examples/docker-compose.vl.yml`](examples/docker-compose.vl.yml) runs paperless-ngx with the two containers of
upstream's compose file for NVIDIA GPUs at the tag `v3.8.0`. It keeps the models of both containers on volumes, and its
head names its changes to upstream's file. A card of the SM120 architecture (RTX 50 series, RTX PRO Blackwell) needs
`API_IMAGE_TAG_SUFFIX=paddleocr3.8-nvidia-gpu-sm120` in the `.env` file beside it.

A model server other than the official one behind the API container has to honour the pixel limit of each request
(`mm_processor_kwargs.max_pixels`), because a page that it scales down gives line boxes that miss their lines, with no
error. Its context has to hold the image of the page, the prompt and the token limit of the answer together, and the
section
[`PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS` and `PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS`](#paperless_paddleocr_layout_max_new_tokens-and-paperless_paddleocr_spotting_max_new_tokens)
gives the numbers of the official model server.

The recommended setting for the markdown is `markdown_ignore_labels: []` at the top level of the pipeline file of the
API container. The file that the image ships leaves headers and footers out of the markdown, and with this setting they
stay in the markdown that [`PAPERLESS_PADDLEOCR_CONTENT_FORMAT`](#paperless_paddleocr_content_format) stores. The
[PaddleOCR-VL usage tutorial](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.8.0/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md)
shows in its section "4.4 Pipeline Configuration Adjustment Instructions" how to mount a changed file.

### The OCR pipeline

The high-stability serving container of PaddleX (`paddlex/hps:paddlex3.8-cpu`, built on NVIDIA Triton Inference
Server) runs the general OCR pipeline on a CPU, so a host without an accelerator has an official server as well. The
operator downloads the serving SDK of the OCR pipeline and mounts its `server` folder, whose `pipeline_config.yaml` sets
the models of the pipeline. The server answers `POST /v2/models/ocr/infer` on port 8000. In a test run with 8 CPUs it
took 2.0 GiB of memory after its requests. In another test run with two such servers of 8 CPUs each, the server whose
`pipeline_config.yaml` names the recognition model `cyrillic_PP-OCRv5_mobile_rec` took 1.25 GiB after its requests,
and the server with the models of the SDK (recognition model `PP-OCRv6_medium_rec`) 1.75 GiB. With the 64 MB of shared
memory that Docker gives a container by default, the server fails to load its model and exits, so it needs `shm_size`
of 1 GB.

**A second script.** The key `SubModules.TextRecognition.model_name` of `pipeline_config.yaml` names the recognition
model, and the
[text recognition tutorial](https://github.com/PaddlePaddle/PaddleX/blob/v3.8.0/docs/module_usage/tutorials/ocr_modules/text_recognition.en.md)
of PaddleX lists the models. A script that the model of a server does not read takes a second server: a second service
with a copy of the folder `server`, whose `pipeline_config.yaml` names another model, and an entry of its own in the
server list. In the test run of [Language handling](#language-handling), a server with the Cyrillic model read three
pages whole, and [`PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY`](#paperless_paddleocr_multi_lang_strategy) states what it
misread on a fourth.

Upstream guide: the
[PaddleX serving guide](https://github.com/PaddlePaddle/PaddleX/blob/v3.8.0/docs/pipeline_deploy/serving.en.md), section
"2. High-Stability Serving".

[`examples/docker-compose.ocr.yml`](examples/docker-compose.ocr.yml) runs paperless-ngx with this server, and its head
holds the commands that download the SDK.

### No authentication

Neither server asks for authentication. The compose examples therefore publish no port of a server, and paperless-ngx
reaches it over the network of the compose project. The OCR container opens port 8001 (gRPC) and port 8002 (metrics)
as well. To reach a server on another host, put it behind a reverse proxy that asks for a header, such as
`Authorization: Bearer <token>`, and give the plugin that header in
[`PAPERLESS_PADDLEOCR_AUTH_HEADER`](#paperless_paddleocr_auth_header). A proxy that removes or rewrites the path of the
URL needs the explicit kind of the entry in the server list.

### The first start

The plugin checks no server before the first page and sends no failed request again. A document that paperless-ngx
consumes while its server is not up fails with an error that names the URL of the server and
[`PAPERLESS_PADDLEOCR_SERVERS`](#paperless_paddleocr_servers), and it has to be processed again.

**PaddleOCR-VL.** In a test run, the image of the model server (`paddleocr-genai-vllm-server`, tag
`paddleocr3.8-nvidia-gpu-vllm0.19.0`) was a download of 9.7 GB and took 32.8 GB on disk, and the API image for SM120
cards (`paddleocr-vl`, tag `paddleocr3.8-nvidia-gpu-sm120`) a download of 5.8 GB that took 16 GB. At its first start the
model server downloads the vision-language model (1.8 GB), and the API container the layout model (141 MB). The first
start of the model server took about 8 minutes. Upstream's compose file gives the health check of the model server a
start period of 300 s, so `docker compose up` gave up on the API container in that run. The example sets 900 s.

`docker compose up` of `examples/docker-compose.vl.yml` starts paperless-ngx only once the model server is healthy,
because the API container keeps upstream's condition that it starts once the model server is healthy. paperless-ngx
waits for no health check of the API container, which loads its layout model after it starts. A document that
paperless-ngx consumes in that time fails and has to be processed again.

**The OCR pipeline.** The image `paddlex/hps:paddlex3.8-cpu` is 4.7 GB. At its start the server downloads 177 MB of
models into its container, and in a test run it answered 20 to 25 seconds after the start. The example keeps the models
on no volume, so a new container downloads them again. paperless-ngx waits for no health check of this server either.

## Installation

Each install path adds the plugin package alone, because paperless-ngx already holds its dependencies. Pick the method
that matches your environment:

| Method | When to use |
| --- | --- |
| **A. Custom Docker image (recommended)** | Docker / Docker Compose deployments. |
| **B. Bootstrap script** | Managed paperless containers where you can mount into `/custom-cont-init.d/` but cannot rebuild the image. |
| **C. Non-Docker host install** | paperless-ngx running directly on a host / VM. |

### A. Custom Docker image (recommended)

[`examples/Dockerfile`](examples/Dockerfile) fetches the plugin source of a Git ref from this repository at build time,
builds the wheel, and installs it onto `ghcr.io/paperless-ngx/paperless-ngx`:

```bash
docker build \
    --build-arg PLUGIN_REF=master \
    -f examples/Dockerfile \
    -t paperless-paddleocr .
```

Build args:

- `PAPERLESS_TAG`: paperless-ngx base image tag (default `latest`). Set a tag that names one release, with three parts
  such as `3.6.2`, for reproducible builds.
- `PLUGIN_REF`: Git ref to build the plugin from (default `master`). Set a
  [release tag](https://github.com/flobernd/paperless-paddleocr/releases) for reproducible builds.
- `PLUGIN_SRC`: source of the plugin (default this repository at `PLUGIN_REF`). Set `.` for the checkout that is the
  build context.

The result is a drop-in replacement for the paperless-ngx image, and both compose examples build it. In the top folder
of a checkout, this command builds the image with the plugin of the checkout:

```bash
docker build \
    --build-arg PLUGIN_SRC=. \
    -f examples/Dockerfile \
    -t paperless-paddleocr:local .
```

### B. Bootstrap script (Compose, no custom image)

[`setup.sh`](setup.sh) installs a plugin artifact into the interpreter that runs paperless-ngx. paperless-paddleocr is
not published to PyPI, so build a wheel first, with either of these:

```bash
# Either:
pip wheel --no-deps "git+https://github.com/flobernd/paperless-paddleocr.git@master"

# ...or with the stage plugin of examples/Dockerfile, whose image holds the wheel in /dist:
docker build -f examples/Dockerfile --target plugin --build-arg PLUGIN_REF=master \
    -t paddleocr-plugin-builder "https://github.com/flobernd/paperless-paddleocr.git#master"
docker create --name paddleocr-extract paddleocr-plugin-builder
docker cp paddleocr-extract:/dist/. ./dist/
docker rm paddleocr-extract
```

Replace each `master` with a release tag for a reproducible artifact.

The script goes at the top of `/custom-cont-init.d/`. The artifact, a `paperless_paddleocr-*.whl` or a
`paperless-paddleocr.tar.gz`, goes into the subdirectory `paperless-paddleocr/`, because the paperless-ngx image runs
every file at the top of that folder with bash at each start and skips directories:

```text
custom-cont-init.d/
├── setup.sh
└── paperless-paddleocr/
    └── paperless_paddleocr-<version>-py3-none-any.whl
```

Mount the folder in the compose file of paperless-ngx, for example `- ./custom-cont-init.d:/custom-cont-init.d:ro`. The
image runs nothing from it unless the folder and its top-level entries belong to root and others cannot write them. It
does not look inside `paperless-paddleocr/`, and the script installs the files there as root, so only root should be
able to write them.

A script that fails, as `setup.sh` does without an artifact, does not stop the container: paperless-ngx then runs
without the plugin and gives each document to its built-in parser, so check the log of the container for the line with
`bootstrap complete` that the script prints at the end of a run that passed.

The script skips the install when the plugin is installed, so a restart of the same container installs nothing. A
recreated container, for example after an image pull, a change to the compose file, or `docker compose down` and `up`,
starts with an empty writable layer, and the script installs the artifact again.

### C. Non-Docker host install

Install the plugin from a Git ref into the venv that runs paperless-ngx:

```bash
pip install "git+https://github.com/flobernd/paperless-paddleocr.git@master"
```

Replace `master` with a release tag or a commit SHA for a reproducible install. Then restart paperless-ngx, which
discovers the parser through its `paperless_ngx.parsers` entry point.

### After the install

Set [`PAPERLESS_PADDLEOCR_SERVERS`](#paperless_paddleocr_servers) to the URL of a server. At its start, paperless-ngx
logs the plugin:

```text
Loaded third-party parser 'Paperless-ngx PaddleOCR Parser' v<version> by Florian Bernd (entrypoint: 'paddleocr').
```

Each document that the plugin handles logs:

```text
Document handled by third-party parser 'Paperless-ngx PaddleOCR Parser' v<version> …
```

## Updating

Rebuild the custom image with the recipe of the ref that `PLUGIN_REF` names, and recreate the container. If
`PLUGIN_REF` names a release tag, set the newer tag first.

A bootstrap install skips the plugin when a version of it is installed, so a restart of the same container keeps the old
version. Replace the artifact in `paperless-paddleocr/` with that of the new ref and recreate the container, which
starts without the plugin, so the script installs the new artifact. The script installs the first artifact it finds, so
an older one left beside the new one can be installed again.

For a host install, remove the plugin with `pip uninstall paperless-paddleocr` and run the install again. pip keeps an
installed plugin whose version equals that of the ref, and each commit of `master` between two releases carries the
same version.

Update a PaddleOCR server on its own, with a newer image tag.

### From release 0.2.0

Release 0.3.0 runs no PaddleOCR model in paperless-ngx. These parts of release 0.2.0 are gone:

- The engines `classic-cpu`, `classic-gpu` and `vl-remote`.
- The model cache at `/usr/src/paperless/.paddlex`. A volume mounted there can go.
- The recipes `examples/Dockerfile.classic-cpu`, `Dockerfile.classic-gpu` and `Dockerfile.vl-remote` with their compose
  files, `examples/vllm_config.yaml` and the script `setup-gpu.sh`. [`examples/Dockerfile`](examples/Dockerfile) and
  [`setup.sh`](setup.sh) take their place.
- The requirement files `paddle-requirements.txt`, `paddle-requirements-gpu.txt` and `paddle-requirements-vl.txt`.
- The worker venv at `/opt/paperless-paddleocr/venv`, in which the engines ran PaddlePaddle and PaddleOCR.

A server takes the place of each engine:

| Engine of 0.2.0 | Server of 0.3.0 |
| --- | --- |
| `classic-cpu`, `classic-gpu` | [The OCR pipeline](#the-ocr-pipeline) in the high-stability container |
| `vl-remote` | [PaddleOCR-VL](#paddleocr-vl): the API container in front of the model server |

For `vl-remote`, the server list names the `/layout-parsing` endpoint of the API container. The model server that
`PAPERLESS_PADDLEOCR_VL_SERVER_URL` named takes no request of the plugin.

These settings are gone, and the plugin uses none of them:

- `PAPERLESS_PADDLEOCR_ENGINE`.
- `PAPERLESS_PADDLEOCR_LANGUAGE`. The server list selects the servers (see [Language handling](#language-handling)).
- `PAPERLESS_PADDLEOCR_PYTHON`.
- `PAPERLESS_PADDLEOCR_VL_API_KEY`. A proxy with [`PAPERLESS_PADDLEOCR_AUTH_HEADER`](#paperless_paddleocr_auth_header)
  protects a server.
- `PAPERLESS_PADDLEOCR_VL_MODEL_NAME` and `PAPERLESS_PADDLEOCR_VL_PIPELINE_VERSION`.
- `PAPERLESS_PADDLEOCR_VL_SERVER_URL`. The server list takes its place.
- `PAPERLESS_PADDLEOCR_WORKER_TIMEOUT`. [`PAPERLESS_PADDLEOCR_TIMEOUT`](#paperless_paddleocr_timeout), with the same
  default of 600 seconds, limits each wait for data from a server.

Remove the `paddle_*` keys of `PAPERLESS_OCR_USER_ARGS` that release 0.2.0 read and 0.3.0 does not:
`paddle_det_model_dir`, `paddle_det_model_name`, `paddle_engine`, `paddle_rec_model_dir`, `paddle_rec_model_name`,
`paddle_vl_api_key`, `paddle_vl_model_name`, `paddle_vl_pipeline_version` and `paddle_vl_server_url`. The parser drops
a `paddle_vl_api_key` with a warning in each run, as the row of `PAPERLESS_OCR_USER_ARGS` in
[Honoured paperless-ngx settings](#honoured-paperless-ngx-settings) says.

`PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY` and `PAPERLESS_PADDLEOCR_SCORE` stay. The strategy combines the passes of
several `ocr` servers where it combined the passes of several languages. `PAPERLESS_PADDLEOCR_SERVERS` is required:
until it is set, each document fails with an error that names the variable and the section
[`PAPERLESS_PADDLEOCR_SERVERS`](#paperless_paddleocr_servers).

The parser now counts as a remote service in each installation, so
[`PAPERLESS_REMOTE_OCR_MODE`](#paperless_remote_ocr_mode) applies to it. An installation that ran `classic-cpu` or
`classic-gpu` with `PAPERLESS_REMOTE_OCR_MODE=workflow_only` gives each document that is not marked for remote OCR to
the built-in parser.

Page rotation takes the orientation from the `tesseract` program where release 0.2.0 asked the orientation model of
PaddleOCR. `PAPERLESS_OCR_ROTATE_PAGES_THRESHOLD` therefore compares the confidence of Tesseract, as with the built-in
parser, where release 0.2.0 compared a probability of 0 to 100. Check a threshold that you raised for release 0.2.0.

The tag [`0.2.0`](https://github.com/flobernd/paperless-paddleocr/tree/0.2.0) keeps the old plugin. An installation that
stays on it takes the recipe or the bootstrap script of that tag and builds the plugin from the tag, for example with
`PLUGIN_REF=0.2.0`.

## Environment

The plugin reads its own configuration from `PAPERLESS_PADDLEOCR_*` environment variables. The standard
`PAPERLESS_OCR_*` variables (see [Honoured paperless-ngx settings](#honoured-paperless-ngx-settings)) keep working,
except that `PAPERLESS_OCR_LANGUAGE` selects no model and no server.

| Variable | ocrmypdf option | Values | Default |
| --- | --- | --- | --- |
| `PAPERLESS_PADDLEOCR_AUTH_HEADER` | none | `Name: value` | unset |
| `PAPERLESS_PADDLEOCR_CONTENT_FORMAT` | `paddle_content_format` | `markdown`, `text` | `text` |
| `PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS` | `paddle_layout_max_new_tokens` | a number of tokens | `4096` |
| `PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS` | `paddle_layout_options` | a JSON object | empty |
| `PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS` | `paddle_markdown_ignore_labels` | block labels, comma-separated | empty, so the pipeline file of the server decides |
| `PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY` | `paddle_multi_lang_strategy` | `merge`, `winner` | `winner` |
| `PAPERLESS_PADDLEOCR_OCR_OPTIONS` | `paddle_ocr_options` | a JSON object | empty |
| `PAPERLESS_PADDLEOCR_SCORE` | none | an integer | `15` |
| `PAPERLESS_PADDLEOCR_SERVERS` | `paddle_servers` | the server list | required |
| `PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS` | `paddle_spotting_max_new_tokens` | a number of tokens | `8192` |
| `PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS` | `paddle_spotting_options` | a JSON object | empty |
| `PAPERLESS_PADDLEOCR_TIMEOUT` | `paddle_timeout` | seconds, 1 or more | `600` |
| `PAPERLESS_PADDLEOCR_VL_MODE` | `paddle_vl_mode` | `combined`, `layout`, `spotting` | `combined` |

A key of `PAPERLESS_OCR_USER_ARGS` with the name of an ocrmypdf option takes precedence over the variable. An unknown
value of a variable with fixed values, or a value that is no integer, logs a warning, and the plugin takes the default.
A list of labels that is no string, a server list that the plugin refuses, a timeout below 1 and an unknown value in the
user args fail each document with an error that names the variable and the option. A value of one of the three
`PAPERLESS_PADDLEOCR_*_OPTIONS` variables that is no JSON object, or that names a field that the plugin refuses, fails
each document in the same way.

`PAPERLESS_OCR_USER_ARGS` holds the value of each of these three options as one string, with its inner quotes escaped:

```json
{"paddle_layout_options": "{\"useOcrForImageBlock\": true}"}
```

### `PAPERLESS_PADDLEOCR_SERVERS`

The PaddleOCR servers that the plugin sends its requests to, as a comma-separated list:

```text
list  = entry *( "," entry )
entry = [ kind "=" ] url
kind  = "ocr" / "vl"
```

White space around an entry is ignored. The kind `vl` is the [PaddleOCR-VL](#paddleocr-vl) API container, and `ocr` is
[the OCR pipeline](#the-ocr-pipeline) in the high-stability container. An entry that starts with `ocr=` or `vl=` has
that kind. Each other entry is a URL whose path gives the kind: a path that ends with `/layout-parsing` is `vl`, and one
that ends with `/v2/models/ocr/infer` is `ocr`.

The plugin probes nothing to learn the kind. It sends each request to the URL as written and appends no path, so a
server behind a proxy that removes or rewrites the path takes the explicit kind. Two examples:

- `http://paddleocr-vl-api:8080/layout-parsing` is one PaddleOCR-VL server.
- `ocr=https://ocr.example.org/latin, ocr=https://ocr.example.org/cyrillic` is two OCR pipeline servers behind a proxy.

The plugin refuses an empty list, an entry whose kind neither its prefix nor its path gives, and a `vl` entry beside
another entry. The strategies of `PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY` compare the confidences of words, and a
PaddleOCR-VL answer has none, so a `vl` entry is the only entry of its list.

The server list reaches the log of paperless-ngx, in the ocrmypdf arguments at debug level and in the error of a failed
request. A secret therefore goes into [`PAPERLESS_PADDLEOCR_AUTH_HEADER`](#paperless_paddleocr_auth_header), which
reaches no log.

Default: unset, and each document fails until it is set.

### `PAPERLESS_PADDLEOCR_VL_MODE`

The requests for a page to a PaddleOCR-VL server. The layout request answers with the blocks of the page, such as a
paragraph, a heading or a table, each with its box and its text in the reading order of the model, and with the
markdown of the page. The spotting request answers with each text line and its box, and with no structure.

| Mode | Requests for a page | Line boxes in the text layer | Stored text and reading order | Markdown |
| --- | --- | --- | --- | --- |
| `combined` (default) | Two: layout, then spotting | Exact | Of the model | Yes |
| `layout` | One | Estimated | Of the model | Yes |
| `spotting` | One | Exact | Of the reading-order code of the plugin | No |

In **`combined`**, the spotting answer gives the place of each line and the layout answer each word. It costs two passes
of the model for a page, and a failure of either request fails the document. The stored text comes from the layout
answer. A block whose text the spotting request did not find takes estimated lines. A spotted line without layout text,
such as a line inside a picture, is in neither the text layer of the archive PDF nor the stored text. The server reads
the text inside a picture where its pipeline file holds `use_ocr_for_image_block: True` or where
[`PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS`](#paperless_paddleocr_layout_options-paperless_paddleocr_ocr_options-and-paperless_paddleocr_spotting_options)
holds `{"useOcrForImageBlock": true}`.

**`layout`** places each block at its box and estimates its lines from the shape of the box and the length of its
text, so the highlight of a search hit in a PDF viewer is approximate. The stored text is the same as in `combined`. The
server joins a paragraph that goes on in the next column into one block, and the plugin spreads its text over the boxes
of its parts by their areas. The stored text and the markdown keep such a paragraph whole.

**`spotting`** has neither markdown nor the reading order of the model. The plugin orders the lines in the banded
reading order of [Performance notes](#performance-notes), and a document in the `markdown` format stores this plain
text. The plugin reads a table of short cells row by row, each cell on a line of its own, and the mode `combined` gives
one line for each row of a table.

In each mode the words of a line spread across the box of the line, because no answer of the model holds a box for a
single word. The setting applies to a `vl` server alone.

### `PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS` and `PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS`

The most tokens that the model of a PaddleOCR-VL server writes in one recognition: one block in a layout request, and
the whole page in a spotting request. The layout limit acts in the modes `combined` and `layout` of
`PAPERLESS_PADDLEOCR_VL_MODE`, and the spotting limit in `combined` and `spotting`. Both settings apply to a `vl` server
alone.

An answer that reaches its limit ends there with no error. In a test run a spotting answer under a limit of 4096 tokens
lost the last lines of a page of 150 lines, and a limit of 8192 held each line. The model server of release 3.8.0 holds
16384 tokens for the image of the page, the prompt and the answer together. It refuses a limit of 16383 or more with
HTTP 500, which fails the document, and a limit of 16200 passed in a test run. An answer that needs more room than the
model server holds ends with no error as well: in a test run under a limit of 16200, the spotting answer for a page of
1040 lines came with HTTP 200 and held 942 items, which name 919 of the lines. In `combined`, the words of a line that
the spotting answer misses stand on the nearest spotted line of their block in the archive PDF.

The plugin checks neither value. The server refuses a value below 1 with HTTP 422 and a message that names
`maxNewTokens`.

Default: `4096` for the layout limit, which is the limit that the server applies to a request that names none, and
`8192` for the spotting limit.

### `PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS`, `PAPERLESS_PADDLEOCR_OCR_OPTIONS` and `PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS`

Further fields for one kind of request, as a JSON object with the field names of the server as keys. With
`{"useOcrForImageBlock": true}` as the layout value, for example, a PaddleOCR-VL server also reads the text inside
pictures.

`PAPERLESS_PADDLEOCR_OCR_OPTIONS` acts on an `ocr` server alone, and its fields go into the one request for a page. The
two others act on a `vl` server alone. The fields of `PAPERLESS_PADDLEOCR_LAYOUT_OPTIONS` go into the layout request of
the modes `combined` and `layout` of `PAPERLESS_PADDLEOCR_VL_MODE`, and the fields of
`PAPERLESS_PADDLEOCR_SPOTTING_OPTIONS` into the spotting request of the modes `combined` and `spotting`.

Upstream documents the fields in two tables:

- For a `vl` server, section "4.3 Client-Side Invocation" of the
  [PaddleOCR-VL usage tutorial](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.8.0/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md).
- For an `ocr` server, section "3. Development Integration/Deployment" of the
  [OCR pipeline tutorial](https://github.com/PaddlePaddle/PaddleX/blob/v3.8.0/docs/pipeline_usage/tutorials/ocr_pipelines/OCR.en.md)
  of PaddleX.

The plugin refuses these fields, and a value that names one fails each document:

| Reason | Fields of a `vl` server | Fields of an `ocr` server |
| --- | --- | --- |
| The plugin sets the field in its requests. | `file`, `fileType`, `prettifyMarkdown`, `promptLabel`, `returnMarkdownImages`, `useDocOrientationClassify`, `useDocUnwarping`, `useLayoutDetection`, `visualize` | `file`, `fileType`, `returnWordBox`, `useDocOrientationClassify`, `useDocUnwarping`, `visualize` |
| The plugin does not read what the field asks for. | `logId`, `mergeTables`, `outputFormats`, `relevelTitles`, `restructurePages` | `logId` |
| The field puts markup into the stored text. | `formatBlockContent` | none |
| The field has a variable of its own. | `markdownIgnoreLabels`, `maxNewTokens` | none |

Set `markdownIgnoreLabels` with
[`PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS`](#paperless_paddleocr_markdown_ignore_labels), and `maxNewTokens` with
`PAPERLESS_PADDLEOCR_LAYOUT_MAX_NEW_TOKENS` or `PAPERLESS_PADDLEOCR_SPOTTING_MAX_NEW_TOKENS`.

The plugin sends a field name that it does not know for the request, such as a misspelled one or a layout field in the
spotting value, and logs a warning that names the variable and the field. The server ignores a name that it does not
know and reports no error, so the warning is the one trace of a misspelled field.

The plugin sends `useTextlineOrientation` as false to an `ocr` server where the OCR value does not name it, whatever the
pipeline file of the server says. The OCR value `{"useTextlineOrientation": true}` takes precedence over that default.

Default: empty, which adds no field.

### `PAPERLESS_PADDLEOCR_CONTENT_FORMAT`

What paperless-ngx stores as the content of a document: `text`, the plain text of each page, or `markdown`. With `text`,
the content of each page ends with a line break, so the next page starts on a line of its own. The invisible text layer
of the archive PDF is plain text in each format.

With `markdown`, a page that a PaddleOCR-VL server read in the mode `combined` or `layout` stores the markdown of its
layout answer. A page of the OCR pipeline, a page in the mode `spotting`, and a page whose layout answer holds no
markdown store their plain text.

With `markdown`, a table stays the HTML that the server wrote, such as `<table><tr><td>…`. The pipeline file of the
server decides which blocks the markdown leaves out. By default these are the header, the footer, the page number, the
footnotes and the aside text of a page, which the plain text keeps.
[`PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS`](#paperless_paddleocr_markdown_ignore_labels) replaces the list of that
file. The plugin removes the link `![](imgs/…)` that the server writes for an image block, because it requests no image.
The content of each page ends with a blank line, so the next page starts a paragraph of its own.

> [!NOTE]
> The OCR mode of paperless-ngx decides whether paperless-ngx stores the content of the plugin, with the markdown of
> each page that has one, or plain text that it extracts from the archive PDF.
>
> With a page limit (`PAPERLESS_OCR_PAGES`) the stored content is plain text in each mode. When OCR gives no text at
> all for a document, as for a PDF that ocrmypdf rejects as encrypted or signed, the stored content is plain text that
> the input file already held, or empty.
>
> In `auto` mode, the default, paperless-ngx stores the content of the plugin when no page was skipped, and plain text
> when one was. When paperless finds that a document already has text, the pages with text get no OCR.
>
> In `redo` mode paperless-ngx stores the content of the plugin when no page was skipped and the archive PDF keeps no
> text of the input file: no page had an annotation, such as a comment or a stamp, or visible text of its own, such as a
> born-digital page or a page that mixes typed text with a scan, and ocrmypdf removed the old invisible text layer of
> each page. When ocrmypdf refuses `redo` for a file, for example a PDF with a fillable form, or the `redo` run finds no
> text, paperless runs OCR on the file again as in `force` mode, and it stores the content of the plugin when no page
> was skipped. Both need ocrmypdf 17.11 or newer (paperless-ngx 3.2 or newer). In each other `redo` case paperless
> extracts the text from the archive PDF, and the stored content is plain text whatever
> `PAPERLESS_PADDLEOCR_CONTENT_FORMAT` says.
>
> With `PAPERLESS_OCR_MODE=force` paperless-ngx stores the content of the plugin for each document in which no page is
> skipped. `pages` and `skip_big` in `PAPERLESS_OCR_USER_ARGS` skip pages. The cost of `force` is that each page of the
> archive becomes an image, and the text of a typed page is what the server read.

Default: `text`.

### `PAPERLESS_PADDLEOCR_MARKDOWN_IGNORE_LABELS`

The labels of the blocks that the markdown of a page leaves out, as a comma-separated list such as
`header, footer, number`. White space around a label is ignored, and an entry that is empty after that is left out.

The setting acts on the layout request of the modes `combined` and `layout` of `PAPERLESS_PADDLEOCR_VL_MODE`, and so on
the stored content of the format `markdown` alone. The plain text and the text layer of the archive PDF keep each block.

The plugin sends the list only where it holds a label, and the list then replaces `markdown_ignore_labels` of the
pipeline file of the PaddleOCR-VL server. In each other case that file decides. By default it leaves out the blocks of
seven labels: `aside_text`, `footer`, `footer_image`, `footnote`, `header`, `header_image` and `number`. With
`markdown_ignore_labels: []` in the file, as the section [PaddleOCR-VL](#paddleocr-vl) recommends, the markdown keeps
each block.

The plugin checks no label, and a label that no block carries leaves nothing out. An operator who cannot change the
pipeline file therefore sets such a label, for example `none`, and the markdown keeps each block.

Releases 0.3.0 and 0.3.1 sent the empty list where the setting held no label, which kept each block. An installation
that updates from one of them, stores markdown and sets no label list loses the header, the footer, the page number,
the footnotes and the aside text from the stored markdown of its next documents, until the pipeline file or this
variable keeps them.

A page whose markdown comes back empty, such as a page whose blocks all carry listed labels, stores the plain text of
its blocks, the listed ones included.

Default: empty, so the pipeline file of the server decides.

### `PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY`

How to combine the passes when the server list holds several `ocr` entries. Each page goes to each server, in the
order of the list:

- `winner` (default): keep the page of the pass with the highest score, as a run with its server alone writes it. The
  score of a pass is the sum of the confidence of each word times the count of its letters and digits, so a word of
  punctuation alone adds nothing to it. With the two OCR pipeline servers of the test run in
  [Language handling](#language-handling), one with the models of the SDK and one with the Cyrillic recognition model
  `cyrillic_PP-OCRv5_mobile_rec`, the plugin read four pages: a Latin, a Russian and a mixed page, and a page of Russian
  lines with a date, an amount, a phone number and a Latin name. `winner` kept the pass of the server of the SDK on the
  Latin page and that of the Cyrillic server on the three others. The stored content held each line of the Latin, the
  Russian and the mixed page as written. On the page with numbers, the Cyrillic server read two `e` of the Latin name
  as the Cyrillic letter `е`, and each other line read as written. The stored page is that of one pass, so a page reads
  whole only where one server reads each script on it.
- `merge`: NMS-merge the word boxes of all passes. A word with a letter or a digit goes before a word of punctuation
  alone, and the confidence orders the words of each kind. In the same test run, the stored content held each line of
  the Russian and the mixed page as written. A word that a server whose model lacks the script of a line reads as
  letters of another script holds letters too, so it can win on its confidence. A word of that server whose box shares
  less than half of the joint area with each box of the other pass stays beside the words of the line: on the page with
  numbers, the first line read `Счёт № No 2026-0412 от 0T 14.03.2026`, with the words `No` and `0T` of the server of the
  SDK beside `№` and `от`. `merge` also doubled a word on two pages, `et` in the third line of the Latin page
  (`labore et et dolore`) and the `4` of the amount on the page with numbers (`Сумма к оплате: 4 4 250,00 руб.`). The
  line of the Latin name on that page held a second colon after `Получатель:` and the same two Cyrillic `е` as under
  `winner`.

The setting has nothing to combine with one entry, and a `vl` entry is the only entry of its list.

Default: `winner`.

### `PAPERLESS_PADDLEOCR_TIMEOUT`

Seconds that each wait for data from a server may last. A longer wait fails the document with an error that names the
server and this variable. The value limits each wait and not the whole request, so a proxy that sends bytes at
intervals can keep a request open for longer.

The first request after the start of a server can take longer than the rest: in a test run, the first request to
PaddleOCR-VL took 37.8 s. ocrmypdf works on up to `PAPERLESS_THREADS_PER_WORKER` pages of a document at once. A server
that works through one request at a time, as upstream describes the PaddleOCR-VL server of its compose file, queues the
rest, so the wait of a page includes the pages ahead of it.

Default: `600`.

### `PAPERLESS_PADDLEOCR_AUTH_HEADER`

One header that the plugin sends with each request to each server, in the form `Name: value`, for a server behind a
proxy that asks for it. Two examples: `Authorization: Bearer <token>` and `X-Api-Key: <key>`. The plugin splits the
value at its first colon, so the value of the header can hold more colons.

The plugin reads the variable at each request, and its value reaches no ocrmypdf option and no log line. A value
without a colon, with an empty name or value, or with a line break fails each document with an error that names the
variable and leaves the value out. A redirect does not carry the header, because an authenticating proxy can send a
request without a valid login to a login host that the server list does not name.

Default: unset, and the plugin sends no header.

### `PAPERLESS_PADDLEOCR_SCORE`

Parser-registry priority. Higher scores win when more than one parser claims the same MIME type. The built-in Tesseract
parser scores `10`, so the default puts PaddleOCR ahead of Tesseract. Set to `5` to defer to Tesseract while keeping
the plugin available.

Default: `15`.

### `PAPERLESS_REMOTE_OCR_MODE`

The parser declares itself a remote service, so this paperless-ngx setting applies to it. The setting exists from
paperless-ngx 3.1, and a mode set in the application configuration overrides the variable. The default `always` changes
nothing. With `workflow_only`, paperless-ngx gives a document that is not marked for remote OCR to a local parser. The
"Remote OCR" workflow action and the "Use remote OCR" option of "Reprocess" mark a document, and the UI shows them only
when paperless-ngx's own remote engine (Azure AI) is configured. Without that engine, the REST API is the way to mark a
document. That engine scores 20 and this plugin 15 by default, so when that engine is configured, the plugin needs
`PAPERLESS_PADDLEOCR_SCORE` of 20 or more to take any document of a type both support under `always`, and any marked
one under `workflow_only`.

## Honoured paperless-ngx settings

The plugin reads these settings from the same `OcrConfig` dataclass as the Tesseract parser and passes them to
`ocrmypdf.ocr()` in the same way, with one limit: `PAPERLESS_OCR_LANGUAGE` selects no model and no server.

| Setting | Effect |
| --- | --- |
| `PAPERLESS_OCR_LANGUAGE` | Tesseract codes, `+`-separated. The setting selects no model or server, and its first code labels the page in the hOCR (see [Language handling](#language-handling)). |
| `PAPERLESS_OCR_MODE` | `auto` / `force` / `redo` / `off` (`off` skips OCR entirely and just produces PDF/A, with no request to a server). |
| `PAPERLESS_OCR_OUTPUT_TYPE` | `pdf` / `pdfa` / `pdfa-1` / `pdfa-2` / `pdfa-3`. |
| `PAPERLESS_OCR_CLEAN` | `clean` / `clean-final` / `none`. |
| `PAPERLESS_OCR_DESKEW` | Pre-OCR deskew, estimated by a projection-profile analysis of the page raster (range ±5°). |
| `PAPERLESS_OCR_ROTATE_PAGES`, `PAPERLESS_OCR_ROTATE_PAGES_THRESHOLD` | Pre-OCR page rotation by the orientation that the `tesseract` program detects with its OSD data (`--psm 0`), which the paperless-ngx image ships for its built-in parser. The threshold compares the same confidence as with the built-in parser. Without the program or its OSD data, pages keep their stored orientation, and the log holds one warning. |
| `PAPERLESS_OCR_PAGES` | OCR only the first N pages. |
| `PAPERLESS_OCR_IMAGE_DPI` | Fallback DPI for images without DPI metadata. |
| `PAPERLESS_OCR_COLOR_CONVERSION_STRATEGY` | Ghostscript color strategy for PDF/A. |
| `PAPERLESS_OCR_MAX_IMAGE_PIXELS` | Max pixels per page. |
| `PAPERLESS_OCR_USER_ARGS` | JSON-encoded extra kwargs merged into the ocrmypdf call. A key with the name of an option of this plugin takes precedence over its variable (see [Environment](#environment)). The parser drops the key `paddle_vl_api_key` of release 0.2.0 with a warning in each run, so remove it. This plugin goes first in `plugins`, before the plugins the user args list. |
| `PAPERLESS_ARCHIVE_FILE_GENERATION` | Whether to produce searchable PDFs. |

## Language handling

A PaddleOCR server reads the scripts of its models and takes no language setting, so `PAPERLESS_OCR_LANGUAGE` selects
nothing, and the list of servers is the selection. A PaddleOCR-VL server reads each script with one model. An OCR
pipeline server reads the scripts of the recognition model that its `pipeline_config.yaml` names. Each page goes to
each listed `ocr` server, whichever languages the setting lists, so a document in several languages goes to each of
them, and `PAPERLESS_PADDLEOCR_MULTI_LANG_STRATEGY` combines their passes. To drop a language, drop the entry of its
server.

In a test run with two OCR pipeline servers, one with the models of the SDK (recognition model `PP-OCRv6_medium_rec`)
and one with the Cyrillic recognition model `cyrillic_PP-OCRv5_mobile_rec`, the Cyrillic model read the Latin lines as
well, so the server with it read a Latin, a Russian and a mixed page whole on its own. The model of the SDK read the
Russian lines of the Russian and the mixed page as their punctuation alone. On a page of Russian lines with a date, an
amount, a phone number and a Latin name, it also read digits, and it read some Cyrillic letters as Latin letters or
digits that look like them, such as `0T` for `от`.

The first code of `PAPERLESS_OCR_LANGUAGE` labels the page in the hOCR (its `lang`), as the hOCR of Tesseract does, and
ocrmypdf selects the font of the text layer by that code. The plugin reports each listed code as supported, so the
language check of ocrmypdf passes.

A line of a script that runs from right to left, such as Arabic or Hebrew, has these limits. A run of Latin words inside
such a line reads in reverse in the text layer. With ocrmypdf before 17.11 (paperless-ngx 3.0 holds 17.4.2), the first
two words of such a line stand in the text layer without a space between them. The strategy `merge` stores the words of
such a line from the left, so the last word comes first. The reading order of the plugin (see
[Performance notes](#performance-notes)) takes the columns of such a page from left to right.

> [!NOTE]
> For languages written without spaces between words (Chinese, Japanese, Thai, ...) the invisible text layer carries a
> box for each line rather than for each word, so search-hit highlighting in PDF viewers selects whole lines. In the
> mode `layout`, the line estimate breaks a text between words alone, so each reading line of such a text gets one box
> across its share of the block. The one cut inside such a line falls at the border between two boxes of a paragraph
> that the server joined across a column break. Extracted text and search results are unaffected.

## Performance notes

**Concurrency.** ocrmypdf works on up to `PAPERLESS_THREADS_PER_WORKER` pages of a document at once, and each
paperless-ngx worker process (`PAPERLESS_TASK_WORKERS`) on a document of its own, so the plugin can send that many
requests to a server at the same time. The throughput of pages is that of the server.

**OCR pipeline.** In a test run on 8 CPUs, a page of 10 lines took 2.4 s, and a page of 55 lines with about 600 words
9.7 to 10.8 s. Each `ocr` entry of the server list adds a pass over each page. The choice of `winner` or `merge` does
not change that cost, only how the plugin combines the passes afterwards.

**PaddleOCR-VL.** In a test run on one GPU, a layout request took 0.7 to 2.2 s for a page, after a first request of
37.8 s, and a spotting request took 2.9 to 3.5 s. The mode `combined` sends both.

**Sidecar text** of a page of the OCR pipeline and of a page in the mode `spotting` is rendered in banded reading
order: the plugin cuts the page at the gutters between its columns, so a two-column letter head above a full-width body
reads sender block, recipient block, body. A gutter is white space at least 0.6 line heights wide between two columns of
running text, from a row with text on both sides, or from two overlapping rows that both leave it clear, as the lines of
two offset columns or a tall heading and the lines beside it do, down to a row across it or to white space of two line
heights, and where the plugin reads no columns down to there, down to the last row whose text on the right starts at it.
It needs three rows whose text on the right starts at the gutter, and its width in line heights times the count of those
rows reaches 16, so a gutter of one line height needs 16 such rows. The plugin cuts the tallest gutter of a page first
and reads the rows above it, the column on its left, the column on its right and the rows below it, each part in the
same way. Rows of short cells, as a form or a table holds them, read row by row. A form or a table less than two line
heights above or below running text can read by column with that text. A form whose labels and values are both long
reads by column once its gutter reaches that evidence of 16, and a table whose cells stand too close together to tell
from two columns of text can read in two halves. A line that the server reads across a gutter stays one line, except
under the strategy `merge`, which orders the words of a page and reads it by column where the word boxes leave the
gutter clear. Columns of short entries such as an index can read row by row, and columns with less evidence read across.
A row that narrows a gutter at its left edge, or several small steps of its right edge, can take a run of columns under
that evidence, and the run then reads across. Rotated text and wrap-around figures can still produce odd ordering. A
long line that runs down the page is in the stored text and not in the text layer of the archive PDF, because ocrmypdf
leaves a line of that shape out, and where paperless-ngx takes the content from the archive PDF, as under a page limit
(`PAPERLESS_OCR_PAGES`), the line is in neither. Open an issue with a fixture if you hit something that should be
fixable.

## Troubleshooting

### Plugin is not discovered (no "Loaded third-party parser" log line)

1. Verify the paperless-ngx image supports the parser plugin system (`paperless_ngx.parsers` entry-point group).
   Images older than 3.0 silently ignore plugins.
2. Check that `setup.sh` exited successfully (look for "bootstrap complete" in logs), or that the recipe Dockerfile
   actually installed the plugin (`pip show paperless-paddleocr` inside the container).

## License

Released under the MIT license. See [`LICENSE`](LICENSE) for the full text.
