# enterprise-knowledge-hub

## Initial setup

Make sure you add this file to the root: `.env` (refer to `.env.example`)

To start all services (including EKH): `docker compose up -d`

To start only the infrastructure (Postgres, RabbitMQ, pgAdmin) for local development:

```bash
docker compose up -d postgres rabbitmq pgadmin
```

### Local preflight checklist

Before running locally, verify these items first:

- Start only the infrastructure services: `docker compose up -d postgres rabbitmq pgadmin` (no need to comment out the `ekh` service).
- In `.env`, replace container hostnames with localhost values when running outside Docker (for example `postgres-ekh` and `rabbitmq-ekh` should be `localhost`).
- In `.env`, ensure the service passwords are set: `DB_PASSWORD`, `POSTGRES_PASSWORD`, `PGADMIN_DEFAULT_PASSWORD`, and the RabbitMQ credentials in `RABBITMQ_URL`.
- In `main.py`, keep the cron decorator commented to prevent the scraper from running at startup:

```python
# @crons.cron(os.getenv("CRON_WIKIPEDIA_SCRAPE", "* * 1 * *"), name="run_knowledge_base_scraper")
```

- If you change the embedding model, update related model settings accordingly (for example max token length settings).

#### Local embedding model: Mini LM

For local development without GPU, the `sentence-transformers/all-MiniLM-L6-v2` model works well and is lightweight. Use these settings:
Ensure database vector matches embedding dimension

```bash
EMBEDDING_DIMENSIONS=256
EMBEDDING_MODEL_BACKEND=SENTENCE_TRANSFORMER
EMBEDDING_MODEL_CLEANUP=False
EMBEDDING_MODEL_BATCH_SIZE=3
EMBEDDING_MODEL_MAX_LENGTH=256

SENTENCE_TRANSFORMER_IS_CPU=True
SENTENCE_TRANSFORMER_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
PYTORCH_ALLOC_CONF="max_split_size_mb:256,garbage_collection_threshold:0.7,expandable_segments:False"
MODEL_SHOW_PROGRESS=True
```

When using this configuration, remember to also update the embedding dimension in the other config files (see below).

- Keep `WIKIPEDIA_EMBEDDING_MAX_DIMENSIONS` aligned in all places:
  - `.env`
  - `repository/knowledge_wikipedia_model.py` (`VectorField(dimensions=...)`)

### Files for KB implementation

* Wikipedia; ensure you `mkdir wikipedia` within the `./content/` folder and drop your files there.

### Cronjob Setup (Knowledge base links and sources update)
IMPORTANT: For knowledge base scraping cronjob to run, you require a `mkdir wikipedia` within the `./content`
folder, if not already made

Instead of using the crontab, we are using the fastapi-crons library to control cronjobs through our
fastapi server, with cronjob timings configurable in main.py. Cronjobs automatically run on server start.

To manual test the cronjob, visit the /crons/{job_name}/run endpoint (MORE INFO IN FASTAPI SERVER START DOCS)

### Database Setup

- On first run, migration files will run via PeeWee.  
- For historical records for reference = [database documentation](docs/database.md#setup) 

### Running locally

**Requires UV**, see [installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv venv
source .venv/bin/activate
# IF YOUR MACHINE DOESN'T SUPPORT CUDA skip the --extra flag
uv sync --extra cuda
# see how to populate your .content/<kbprovider> folder first in the README.md there
uv run --env-file .env fastapi dev main.py
```

#### Tests

You can run tests via `uv run -m pytest` command.

#### Pre-commit hooks

This project uses [pre-commit](https://pre-commit.com/) to run code quality checks (e.g.`pyupgrade`) before each commit. After cloning, run:

```bash
uv run pre-commit install
```

This only needs to be done once. From then on, hooks run automatically on `git commit`. To run them manually on all files:

```bash
uv run pre-commit run --all-files
```

### CUDA Support

https://developer.nvidia.com/cuda-downloads?target_os=Linux&target_arch=x86_64&Distribution=WSL-Ubuntu&target_version=2.0&target_type=deb_local

### L40 GPU configurations (old)

Those are the configs we used for our first run on the L40 GPU

```bash
EMBEDDING_MAX_DIMENSION=512
EMBEDDING_MODEL_BACKEND=SENTENCE_TRANSFORMER
EMBEDDING_MODEL_BATCH_SIZE=48
EMBEDDING_MODEL_MAX_LENGTH=4096
SENTENCE_TRANSFORMER_MODEL_NAME="/home/shared/repos/Qwen3-Embedding-0.6B"

WIKIPEDIA_PROCESS_BATCH_SIZE=288 # 392 also works

PYTORCH_ALLOC_CONF="garbage_collection_threshold:0.6,expandable_segments:False"
MODEL_SHOW_PROGRESS=False
```

### Running on the ICELAB VM

The default `docker-compose.yml` uses dev-friendly resource limits. On the ICELAB VM (L40 GPU), use the GPU override file to apply high-memory settings:

```bash
EKH_IMAGE_TAG=1.2.4-cuda-8.9 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

This sets the image tag and merges the resource overrides (32g memory, 16g shm, 4 CPUs, etc.) on top of the base config.

## Notes and help

### SSL issues

Corporate firewall might intercepts some http requests and you might end up with a SSL untrusted cert issue.
To fix this you have to install the ICM certificates from the chain that your system doesn't trust.

[Here is how to fix it](./docs/ssl-issue.md).

### WSL Space management

Running this project can be space intensive especially the `./cache/huggingface` folder.

For those running WSL you can easily check what is the  space of the current VDI in PowerShell:

```bash
# replace distro by distro name ... (wsl --list --verbose)
wsl.exe --system -d Ubuntu-22.04 df -h /mnt/wslg/distro
```

Docker clean up that is also safe, it will prune all unused images, containers and volumes that are dangling.

```bash
docker system prune -a --volumes -f
```

## Logger configuration

If you wish to customize the logging level you can do so by dropping in the root directory a `touch ./logging.yaml` file with the following content:

The `disable_existing_loggers: false` is important since it allows you to keep config from the code.

```yaml
version: 1
disable_existing_loggers: false
loggers:
  __main__:
    level: DEBUG
  router.v1.run_management_endpoints:
    level: DEBUG
root:
  level: INFO

```

Keep in mind you can hit http://localhost:8000/logging-info endpoint to get info on current log levels.


## File Descriptions and Repo Structure

`main.py`: Entry point for running the Enterprise Knowledge Hub.
---
### provider/
#### embedding/
- **`base.py`**: Abstract base class for implementing embedding models.
- **`rng_embedder.py`**: Fake embedding generator for testing.
- **`tokenizer.py`**: Tokenizer module.

- **qwen3/**:
  - `embedder_factory.py`: A factory to dynamically select embedding models at runtime.
  - `sentence_transformer.py`: Embedding implementation using sentence transformers.

#### queue/
- **`base.py`**: Abstract base class for queue providers.
- **`RabbitMQ.py`**: Handles RabbitMQ interaction, implementing queue operations defined in base.py.
---
### repository/
- **`base.py`**: Base repository class for databases.
- **`knowledge_wikipedia.py`**: Postgres/pgvector repository for Wikipedia knowledge base.
- **`model.py`**: Persistence models for knowledge base, defining the structure of records stored in
the database (PostgreSQL).
- **`pool_provider.py`**: Handles PostgreSQL communication and database interaction.
- **`run_history.py`**: Postgres/pgvector repository for run-history table.

---
### router/

#### frontend/
- **`index.html`**: The user-facing (developers only) UI served by the Enterprise Knowledge Hub.
- **`frontend.py`**: Python backend for serving the frontend.

- **templates/**:
    - `status.html`: Template page for the dev frontend's status page (run-history table).

- **`models.py`**: Pydantic response models shared by the endpoints.
- **`run_state.py`**: Manages the state of index processing runs.

#### v1/ (mounted at `/api/v1`)
- **`__init__.py`**: Aggregates the v1 routers and sets their prefixes.
- **`run_history.py`**, **`run_metrics.py`**: `/api/v1/metrics/run-history`, `/api/v1/metrics/run-metrics`.
- **`run_management_endpoints.py`**: `/api/v1/knowledge/*` endpoints to manage index runs (registry, state, run, stop).
- **`search_retrieve_endpoints.py`**: `/api/v1/database/*` endpoints to search and retrieve data from the knowledge database.
---
### services/

#### content_scraper/
- **`base_cronjob.py`**: Meant to hold the scripts for knowledgebase content updating cronjob (for example, downloading new wikipedia dumps when available)

#### database/
- **`knowledge_item_service.py`**: Service to query and log to knowledge base table.
- **`run_history_service.py`**: Service to interact with run history table.

#### knowledge/
- **`base.py`**: Core logic for building and running knowledge bases.
- **`models.py`**: Data models for knowledge base items.
- **`batch_handler.py`**: BatchHandler class to process multiple items together, improving efficiency and reducing overhead in
queue processing.

- **wikipedia/**:
    - **`wikipedia.py`**: Processes Wikipedia XML files and converts them to a format suitable for use in the system (implementing the abstract class)
    - **`models.py`**: Data models for Wikipedia items.

#### queue/
- **`queue_service.py`**: Handles read and write operations in the queue system.
- **`queue_worker.py`**: Manages worker tasks for queue read operations.

## Releasing versions

Versions can be released via the Release mechanism in [GitHub](https://github.com/dto-btn/enterprise-knowledge-hub/releases).

Before releasing a new version, you should update the `<version>` tag in `pyproject.toml` and run `uv lock && uv sync` which is handled by this one simple command: 

`uv version 1.2.6`