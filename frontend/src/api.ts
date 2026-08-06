const base = import.meta.env.VITE_API_BASE || 'http://localhost:8000/api/v1'

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${base}${path}`, { ...init, headers: { 'Content-Type': 'application/json', ...init?.headers } })
  if (!response.ok) throw new Error((await response.json()).detail || `HTTP ${response.status}`)
  return response.json()
}

export type GpuSpec = {
  name: string; category: string; vram_gib: number; compute_capability: number; bandwidth_gbps: number
  architecture: string; bf16_supported: boolean; fp8_supported: boolean; fp4_supported: boolean
  tdp_watts: number; source: string
}

export type GpuInput = {
  model: string; count: number; vram_gib: number; free_vram_gib: number
  compute_capability: number; memory_bandwidth_gbps: number; mig_profile?: string | null
}

export type RecommendationRequest = {
  gpus: GpuInput[]
  top_n: number
}

export type Resources = {
  weights_gib: number; per_gpu_weights_gib: number; replicated_weights_gib: number
  kv_cache_gib: number; per_gpu_kv_cache_gib: number; activation_gib: number; workspace_gib: number; communication_gib: number
  per_gpu_required_gib: number; system_ram_required_gib: number; disk_required_gib: number
  baseline_context_tokens: number; baseline_concurrency: number; method: string; confidence: string
}

export type Performance = {
  decode_tokens_per_second: number[]; prefill_tokens_per_second: number[]; ttft_seconds: number[]
  confidence: string; evidence: string
}

export type Recommendation = {
  family_id: number; artifact_id: number; model: string; task_tags: string[]; license: string
  status: string; score: number; framework: string; quantization: string; format: string
  score_breakdown: { vram_fit: number; speed: number; parallel: number; weights: { vram_fit: number; speed: number; parallel: number } }
  parameters: number; reasons: string[]; warnings: string[]; deployment_command: string
  parallel: { strategy: string; size: number; topology: string; confidence: string }
  resources: Resources; performance: Performance
}

export type Result = {
  catalog_version: string; catalog_generated_at: string; algorithm_version: string
  baseline_context_tokens: number; baseline_concurrency: number; estimation_notice: string
  recommendations: Recommendation[]; excluded: { model: string; status: string; reasons: string[] }[]
}
