import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


@dataclass
class RawFileRecord:
    name: str
    size: int
    sha256: str | None = None


@dataclass
class RawModelRecord:
    source: str
    repo_id: str
    organization: str
    metadata: dict = field(default_factory=dict)
    files: list[RawFileRecord] = field(default_factory=list)


class ModelSourceAdapter(ABC):
    name: str

    @abstractmethod
    async def discover_models(self) -> AsyncIterator[RawModelRecord]: ...

    @abstractmethod
    async def fetch_model_detail(self, source_repo_id: str) -> RawModelRecord: ...

    @abstractmethod
    async def list_files(self, source_repo_id: str) -> list[RawFileRecord]: ...


class JsonHttpAdapter(ModelSourceAdapter):
    endpoint: str
    timeout = 20

    def _get(self, path: str) -> dict | list:
        request = Request(f"{self.endpoint.rstrip('/')}/{path.lstrip('/')}", headers={"User-Agent": "ModelFit-sync/0.1"})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)


class HuggingFaceAdapter(JsonHttpAdapter):
    name = "huggingface"

    def __init__(self, organizations: list[str], endpoint: str | None = None):
        self.organizations = organizations
        self.endpoint = endpoint or os.getenv("HF_ENDPOINT", "https://huggingface.co")

    async def discover_models(self) -> AsyncIterator[RawModelRecord]:
        for organization in self.organizations:
            for item in self._get(f"api/models?author={quote(organization)}"):
                yield RawModelRecord(self.name, item["id"], organization, item)

    async def fetch_model_detail(self, source_repo_id: str) -> RawModelRecord:
        data = self._get(f"api/models/{source_repo_id}")
        return RawModelRecord(self.name, source_repo_id, source_repo_id.split('/')[0], data, await self.list_files(source_repo_id))

    async def list_files(self, source_repo_id: str) -> list[RawFileRecord]:
        data = self._get(f"api/models/{source_repo_id}/tree/main?recursive=true&expand=true")
        return [RawFileRecord(item["path"], item.get("size", 0), item.get("oid")) for item in data if item.get("type") == "file"]


class HFMirrorAdapter(HuggingFaceAdapter):
    name = "hf_mirror"

    def __init__(self, organizations: list[str], endpoint: str | None = None):
        super().__init__(organizations, endpoint or "https://hf-mirror.com")


class ModelScopeAdapter(JsonHttpAdapter):
    name = "modelscope"

    def __init__(self, organizations: list[str], endpoint: str | None = None):
        self.organizations = organizations
        self.endpoint = endpoint or os.getenv("MODELSCOPE_ENDPOINT", "https://modelscope.cn")

    async def discover_models(self) -> AsyncIterator[RawModelRecord]:
        for organization in self.organizations:
            data = self._get(f"api/v1/models?Owner={quote(organization)}&PageSize=100")
            for item in data.get("Data", {}).get("Models", []):
                repo_id = item.get("Path") or f"{organization}/{item['Name']}"
                yield RawModelRecord(self.name, repo_id, organization, item)

    async def fetch_model_detail(self, source_repo_id: str) -> RawModelRecord:
        data = self._get(f"api/v1/models/{source_repo_id}")
        return RawModelRecord(self.name, source_repo_id, source_repo_id.split('/')[0], data, await self.list_files(source_repo_id))

    async def list_files(self, source_repo_id: str) -> list[RawFileRecord]:
        data = self._get(f"api/v1/models/{source_repo_id}/repo/files?Revision=master&Recursive=true")
        return [RawFileRecord(item.get("Name", item.get("Path", "")), item.get("Size", 0), item.get("Sha256")) for item in data.get("Data", {}).get("Files", [])]


class ManualAdapter(ModelSourceAdapter):
    name = "manual"

    def __init__(self, path: str | Path):
        self.records = json.loads(Path(path).read_text()).get("models", [])

    async def discover_models(self) -> AsyncIterator[RawModelRecord]:
        for item in self.records:
            yield RawModelRecord(self.name, item["canonical_repo_id"], item["organization"], item)

    async def fetch_model_detail(self, source_repo_id: str) -> RawModelRecord:
        return next(record async for record in self.discover_models() if record.repo_id == source_repo_id)

    async def list_files(self, source_repo_id: str) -> list[RawFileRecord]:
        record = await self.fetch_model_detail(source_repo_id)
        return [RawFileRecord(**item) for item in record.metadata.get("files", [])]
