<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { api, type GpuSpec, type Recommendation, type Result } from './api'

const loading = ref(false)
const error = ref('')
const result = ref<Result | null>(null)
const selected = ref<number[]>([])
const status = ref<{version?: string; generated_at?: string; age_days?: number; stale?: boolean}>({})
const adminToken = ref(localStorage.getItem('modelfit-admin-token') || '')
const showCatalog = ref(false)
const showRankings = ref(false)
type RankingPeriod = 'day' | 'week' | 'month' | 'trending'
type RankingRow = { variant_permaslug: string; total_prompt_tokens: number; total_completion_tokens: number; count: number; change: number | null }
const rankingPeriod = ref<RankingPeriod>('week')
const rankingRows = ref<RankingRow[]>([])
const rankingLoading = ref(false)
type CatalogModel = { id: number; name: string; organization: string; vendor: string; parameters: number; is_moe: boolean; tasks: string[]; license: string; commercial_use: boolean; releases: {id: number; name: string; max_context_length: number; artifact_count: number}[] }
type ModelDetail = CatalogModel & { active_parameters?: number; releases: {id: number; name: string; repo_id: string; architecture: string; max_context_length: number; num_hidden_layers: number; hidden_size: number; num_attention_heads: number; num_key_value_heads: number; head_dim: number; intermediate_size?: number; num_experts?: number; num_experts_per_token?: number; metadata_confidence: string; tool_calling: boolean; reasoning: boolean; chat_template: boolean; files: {path: string; size_bytes: number; sha: string; source_url: string}[]; artifacts: {id: number; format: string; quantization: string; dtype: string; source: string; official: boolean; size_gib: number; filename: string; internal_path: string}[]}[] }
type ModelScopeModel = { id: string; display_name: string; downloads: number; likes: number; license: string; tasks: string[]; last_modified: string }
const gpuSpecs = ref<GpuSpec[]>([])
const catalogModels = ref<CatalogModel[]>([])
const modelDetail = ref<ModelDetail | null>(null)
const catalogQuery = ref('')
const catalogTask = ref('')
const catalogBusy = ref(false)
const catalogNotice = ref('')
const modelScopeQuery = ref('')
const modelScopeResults = ref<ModelScopeModel[]>([])
const editingModelId = ref<number | null>(null)
const showModelForm = ref(false)
const modelForm = reactive({
  name: '', repo_id: '', organization: '', vendor: '', parameter_count_b: 1, license: 'unknown', commercial_use: false,
  task_tags: 'chat', architecture: 'Qwen2ForCausalLM', max_context_length: 8192, num_hidden_layers: 1,
  hidden_size: 128, num_attention_heads: 1, num_key_value_heads: 1, head_dim: 128,
  intermediate_size: null as number | null, num_experts: null as number | null, num_experts_per_token: null as number | null,
  chat_template_available: true, artifact_format: 'safetensors', quantization: 'BF16', artifact_size_gib: 1,
  artifact_filename: 'model.safetensors',
})
const form = reactive({
  gpus: [{ model: 'NVIDIA GeForce RTX 4090', count: 1, vram_gib: 24, free_vram_gib: 22, compute_capability: 8.9, memory_bandwidth_gbps: 1008, mig_profile: null as string | null }],
  top_n: 5,
})

const compared = computed(() => result.value?.recommendations.filter((_, index) => selected.value.includes(index)) || [])
const ageText = computed(() => status.value.version ? `目录 ${status.value.version} · ${status.value.age_days} 天前` : '目录状态读取中')
const gpuTotals = computed(() => form.gpus.reduce((sum, gpu) => ({
  count: sum.count + gpu.count,
  vram: sum.vram + gpu.vram_gib * gpu.count,
  freeVram: sum.freeVram + gpu.free_vram_gib * gpu.count,
  bandwidth: sum.bandwidth + gpu.memory_bandwidth_gbps * gpu.count,
}), { count: 0, vram: 0, freeVram: 0, bandwidth: 0 }))
const filteredModels = computed(() => catalogModels.value.filter(model =>
  (!catalogTask.value || model.tasks.includes(catalogTask.value)) &&
  (!catalogQuery.value || `${model.name} ${model.organization} ${model.vendor}`.toLowerCase().includes(catalogQuery.value.toLowerCase()))
))
const topRankingRows = computed(() => rankingRows.value.slice().sort((a, b) => rankingTokens(b) - rankingTokens(a)).slice(0, 50))
const rankingMax = computed(() => topRankingRows.value[0] ? rankingTokens(topRankingRows.value[0]) : 1)
const compactNumber = new Intl.NumberFormat('zh-CN', { notation: 'compact', maximumFractionDigits: 1 })

function addGpu() { form.gpus.push({ model: '', count: 1, vram_gib: 1, free_vram_gib: 1, compute_capability: 0, memory_bandwidth_gbps: 1, mig_profile: null }) }

// 可搜索 GPU 规格下拉
const openPicker = ref<number | null>(null)
const pickerQuery = ref('')
function togglePicker(index: number) {
  if (openPicker.value === index) { openPicker.value = null; pickerQuery.value = '' }
  else { openPicker.value = index; pickerQuery.value = '' }
}
function closePicker() { openPicker.value = null; pickerQuery.value = '' }
function onPickerInput(index: number, event: Event) {
  if (openPicker.value !== index) openPicker.value = index
  pickerQuery.value = (event.target as HTMLInputElement).value
}
function pickerDisplay(gpu: { model: string }): string {
  if (gpu.model && gpuSpecs.value.some(item => item.name === gpu.model)) return gpu.model
  return ''
}
function pickerFiltered(): GpuSpec[] {
  const q = pickerQuery.value.trim().toLowerCase()
  if (!q) return gpuSpecs.value
  return gpuSpecs.value.filter(s => `${s.name} ${s.architecture} ${s.category}`.toLowerCase().includes(q))
}
function pickerCategories(): string[] {
  return [...new Set(pickerFiltered().map(s => s.category))]
}
function pickerSpecsInCategory(category: string): GpuSpec[] {
  return pickerFiltered().filter(s => s.category === category)
}
function chooseManual(index: number) {
  Object.assign(form.gpus[index], { model: '', vram_gib: 1, free_vram_gib: 1, compute_capability: 0, memory_bandwidth_gbps: 1 })
  closePicker()
}
function applyGpuSpecByName(index: number, name: string) {
  const spec = gpuSpecs.value.find(item => item.name === name)
  if (!spec) return
  Object.assign(form.gpus[index], { model: spec.name, vram_gib: spec.vram_gib, free_vram_gib: spec.vram_gib,
    compute_capability: spec.compute_capability, memory_bandwidth_gbps: spec.bandwidth_gbps })
  closePicker()
}
function importHardware(event: Event) {
  const file = (event.target as HTMLInputElement).files?.[0]
  if (!file) return
  const reader = new FileReader()
  reader.onload = () => {
    try {
      const data = JSON.parse(String(reader.result))
      if (data.schema_version !== '1.0' || !Array.isArray(data.gpus)) throw new Error('仅支持 schema_version=1.0 的 hardware.json')
      form.gpus = data.gpus.map((g: Record<string, number | string | null>) => ({ model: String(g.model), count: 1, vram_gib: Number(g.vram_gib || Number(g.vram_mib) / 1024), free_vram_gib: Number(g.free_vram_gib || Number(g.free_vram_mib) / 1024), compute_capability: Number(g.compute_capability || 0), memory_bandwidth_gbps: Number(g.memory_bandwidth_gbps || 1), mig_profile: null }))
    } catch (e) { error.value = e instanceof Error ? e.message : '硬件文件格式错误' }
  }
  reader.readAsText(file)
}
function saveProfile() { localStorage.setItem('modelfit-profile', JSON.stringify(form)); error.value = 'GPU 配置已保存在当前浏览器' }
function validGpu(g: typeof form.gpus[number]): boolean {
  return !!g.model && g.model.trim() !== '' && Number.isInteger(g.count) && g.count >= 1 && g.count <= 256
    && g.vram_gib > 0 && g.vram_gib <= 2048 && g.free_vram_gib > 0 && g.free_vram_gib <= g.vram_gib
    && g.compute_capability >= 0 && g.compute_capability <= 20 && g.memory_bandwidth_gbps > 0
}
function validForm(): boolean {
  return form.gpus.length > 0 && form.gpus.length <= 64 && form.gpus.every(validGpu) && Number.isInteger(form.top_n) && form.top_n >= 1 && form.top_n <= 20
}
async function submit() {
  if (form.gpus.length === 0) { error.value = '请至少添加一张 GPU'; return }
  if (form.gpus.length > 64) { error.value = '最多添加 64 种 GPU 配置'; return }
  if (!form.gpus.every(validGpu)) { error.value = '部分 GPU 信息无效：请检查型号、数量（1-256 整数）、显存（≤2048，可用≤总且>0）、Compute Capability（0-20）、带宽是否填写完整'; return }
  if (!Number.isInteger(form.top_n) || form.top_n < 1 || form.top_n > 20) { error.value = '返回方案数量 Top N 必须为 1-20 的整数'; return }
  loading.value = true; error.value = ''; result.value = null; selected.value = []
  try { result.value = await api<Result>('/recommendations', { method: 'POST', body: JSON.stringify({ gpus: form.gpus, top_n: form.top_n }) }) }
  catch (e) { error.value = e instanceof Error ? e.message : '推荐失败' }
  finally { loading.value = false }
}
function parallelLabel(strategy: string, size: number): string {
  if (strategy === 'tensor_parallel') return `TP × ${size}`
  if (strategy === 'layer_split') return `Layer × ${size}`
  return '单卡'
}
function scoreFormula(item: Recommendation): string {
  const b = item.score_breakdown
  return `${b.vram_fit} × ${b.weights.vram_fit * 100}% + ${b.speed} × ${b.weights.speed * 100}% + ${b.parallel} × ${b.weights.parallel * 100}% = ${item.score}`
}
function adminHeaders() { return { 'X-Admin-Token': adminToken.value } }
function saveAdminToken() { localStorage.setItem('modelfit-admin-token', adminToken.value) }
async function loadCatalog() { catalogModels.value = await api<CatalogModel[]>('/models') }
function rankingTokens(row: RankingRow) { return row.total_prompt_tokens + row.total_completion_tokens }
async function loadRankings() {
  rankingLoading.value = true; error.value = ''
  try {
    const response = await fetch(`https://openrouter.ai/api/frontend/v1/rankings/models?view=${rankingPeriod.value}`)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const payload = await response.json()
    if (!Array.isArray(payload.data)) throw new Error('数据格式错误')
    rankingRows.value = payload.data
  } catch (e) { error.value = `OpenRouter 排行榜加载失败：${e instanceof Error ? e.message : '未知错误'}` }
  finally { rankingLoading.value = false }
}
function goHome() { showCatalog.value = false; showRankings.value = false }
async function toggleCatalog() {
  const next = !showCatalog.value; goHome(); showCatalog.value = next
  if (next) await loadCatalog()
}
async function toggleRankings() {
  const next = !showRankings.value; goHome(); showRankings.value = next
  if (next && !rankingRows.value.length) await loadRankings()
}
async function openModel(id: number) { modelDetail.value = await api<ModelDetail>(`/models/${id}`) }
function startCreate() {
  editingModelId.value = null
  Object.assign(modelForm, { name: '', repo_id: '', organization: '', vendor: '', parameter_count_b: 1, license: 'unknown', commercial_use: false,
    task_tags: 'chat', architecture: 'Qwen2ForCausalLM', max_context_length: 8192, num_hidden_layers: 1, hidden_size: 128,
    num_attention_heads: 1, num_key_value_heads: 1, head_dim: 128, intermediate_size: null, num_experts: null,
    num_experts_per_token: null, chat_template_available: true, artifact_format: 'safetensors', quantization: 'BF16',
    artifact_size_gib: 1, artifact_filename: 'model.safetensors' })
  showModelForm.value = true
}
function startEdit() {
  if (!modelDetail.value?.releases[0]?.artifacts[0]) return
  const model = modelDetail.value, release = model.releases[0], artifact = release.artifacts[0]
  editingModelId.value = model.id
  Object.assign(modelForm, { name: model.name, repo_id: release.repo_id, organization: model.organization, vendor: model.vendor,
    parameter_count_b: model.parameters / 1e9, license: model.license, commercial_use: model.commercial_use,
    task_tags: model.tasks.join(','), architecture: release.architecture, max_context_length: release.max_context_length,
    num_hidden_layers: release.num_hidden_layers, hidden_size: release.hidden_size, num_attention_heads: release.num_attention_heads,
    num_key_value_heads: release.num_key_value_heads, head_dim: release.head_dim, intermediate_size: release.intermediate_size || null,
    num_experts: release.num_experts || null, num_experts_per_token: release.num_experts_per_token || null,
    chat_template_available: release.chat_template, artifact_format: artifact.format, quantization: artifact.quantization,
    artifact_size_gib: artifact.size_gib, artifact_filename: artifact.filename })
  showModelForm.value = true
}
function modelPayload() {
  return { ...modelForm, parameter_count_total: Math.round(modelForm.parameter_count_b * 1e9),
    task_tags: modelForm.task_tags.split(',').map(x => x.trim()).filter(Boolean),
    intermediate_size: modelForm.intermediate_size || null, num_experts: modelForm.num_experts || null,
    num_experts_per_token: modelForm.num_experts_per_token || null }
}
async function saveCatalogModel() {
  catalogBusy.value = true
  try {
    const path = editingModelId.value ? `/admin/models/${editingModelId.value}` : '/admin/models'
    await api(path, { method: editingModelId.value ? 'PUT' : 'POST', headers: adminHeaders(), body: JSON.stringify(modelPayload()) })
    catalogNotice.value = editingModelId.value ? '模型已更新' : '模型已添加'
    showModelForm.value = false; await loadCatalog()
    if (editingModelId.value) await openModel(editingModelId.value)
  } catch (e) { error.value = e instanceof Error ? e.message : '保存失败' }
  finally { catalogBusy.value = false }
}
async function deleteCatalogModel() {
  if (!modelDetail.value || !window.confirm(`确定删除 ${modelDetail.value.name}？`)) return
  catalogBusy.value = true
  try {
    await api(`/admin/models/${modelDetail.value.id}`, { method: 'DELETE', headers: adminHeaders() })
    catalogNotice.value = '模型已删除'; modelDetail.value = null; await loadCatalog()
  } catch (e) { error.value = e instanceof Error ? e.message : '删除失败' }
  finally { catalogBusy.value = false }
}
async function searchModelScope() {
  catalogBusy.value = true
  try { modelScopeResults.value = await api<ModelScopeModel[]>(`/modelscope/search?query=${encodeURIComponent(modelScopeQuery.value)}&limit=10`) }
  catch (e) { error.value = e instanceof Error ? e.message : 'ModelScope 搜索失败' }
  finally { catalogBusy.value = false }
}
async function importModelScope(repoId: string) {
  catalogBusy.value = true
  try {
    await api('/admin/modelscope/import', { method: 'POST', headers: adminHeaders(), body: JSON.stringify({ repo_id: repoId }) })
    catalogNotice.value = `${repoId} 已加入离线目录`; await loadCatalog()
  } catch (e) { error.value = e instanceof Error ? e.message : 'ModelScope 导入失败' }
  finally { catalogBusy.value = false }
}
async function syncModelScope() {
  catalogBusy.value = true
  try {
    const response = await api<{added: {repo_id: string}[]; checked: number}>('/admin/modelscope/sync?limit=8', { method: 'POST', headers: adminHeaders() })
    const names = response.added.map(model => model.repo_id).join('、')
    catalogNotice.value = `检查 ${response.checked} 个最新/热门模型，新增 ${response.added.length} 个${names ? `：${names}` : ''}`; await loadCatalog()
  } catch (e) { error.value = e instanceof Error ? e.message : 'ModelScope 同步失败' }
  finally { catalogBusy.value = false }
}
onMounted(async () => {
  try { [status.value, gpuSpecs.value] = await Promise.all([
    api<typeof status.value>('/catalog/status'), api<GpuSpec[]>('/gpus')
  ]) }
  catch { error.value = '后端未启动或不可访问' }
})
</script>

<template>
  <header>
    <a class="brand" href="#" @click="goHome">ModelFit</a>
    <div class="freshness" :class="{ stale: status.stale }">● {{ ageText }}</div>
    <button class="link" @click="toggleRankings">{{ showRankings ? '返回推荐' : '模型热度榜' }}</button>
    <button class="link" @click="toggleCatalog">{{ showCatalog ? '返回推荐' : '模型目录' }}</button>
  </header>
  <main v-if="showRankings" class="rankings-page">
    <section class="ranking-head">
      <div><div class="eyebrow">OPENROUTER USAGE RANKINGS</div><h1>模型热度榜</h1><p class="lede">基于 OpenRouter 的真实 Token 使用量，数据由 OpenRouter 提供并约每 5 分钟更新。</p></div>
      <label>统计周期<select v-model="rankingPeriod" :disabled="rankingLoading" @change="loadRankings"><option value="day">今日</option><option value="week">本周</option><option value="month">本月</option><option value="trending">趋势</option></select></label>
    </section>
    <section v-if="rankingLoading" class="panel ranking-empty">排行榜加载中…</section>
    <template v-else-if="topRankingRows.length">
      <section class="panel ranking-chart">
        <h2>Top 10 模型</h2>
        <div v-for="(row, index) in topRankingRows.slice(0, 10)" :key="row.variant_permaslug" class="ranking-bar-row">
          <span>{{ index + 1 }}</span><strong>{{ row.variant_permaslug }}</strong><div><i :style="{ width: `${rankingTokens(row) / rankingMax * 100}%` }"></i></div><b>{{ compactNumber.format(rankingTokens(row)) }}</b>
        </div>
      </section>
      <section class="panel ranking-table">
        <div class="ranking-table-head"><div><h2>Top 50</h2><p>按输入与输出 Token 总量排序</p></div><a href="https://openrouter.ai/rankings#top-models" target="_blank" rel="noreferrer">查看数据来源 ↗</a></div>
        <div class="table-scroll"><table><thead><tr><th>排名</th><th>模型</th><th>总 Token</th><th>输入 Token</th><th>输出 Token</th><th>请求数</th><th>变化</th></tr></thead><tbody><tr v-for="(row, index) in topRankingRows" :key="row.variant_permaslug"><td>{{ index + 1 }}</td><td><a :href="`https://openrouter.ai/${row.variant_permaslug}`" target="_blank" rel="noreferrer">{{ row.variant_permaslug }}</a></td><td>{{ compactNumber.format(rankingTokens(row)) }}</td><td>{{ compactNumber.format(row.total_prompt_tokens) }}</td><td>{{ compactNumber.format(row.total_completion_tokens) }}</td><td>{{ compactNumber.format(row.count) }}</td><td :class="{ positive: Number(row.change) > 0, negative: Number(row.change) < 0 }">{{ row.change == null ? '新上榜' : `${row.change > 0 ? '+' : ''}${(row.change * 100).toFixed(1)}%` }}</td></tr></tbody></table></div>
      </section>
    </template>
    <section v-else class="panel ranking-empty">暂无排行数据</section>
    <p v-if="error" class="error">{{ error }}</p>
  </main>
  <main v-else-if="showCatalog" class="model-catalog">
    <div class="catalog-head"><div><div class="eyebrow">OFFLINE MODEL CATALOG</div><h1>离线模型目录</h1><p class="lede">当前活动目录的全部模型、版本和可部署 Artifact，共 {{ catalogModels.length }} 个模型家族。</p></div><div class="catalog-filters"><label>搜索<input v-model="catalogQuery" placeholder="模型、组织或厂商"></label><label>任务<select v-model="catalogTask"><option value="">全部任务</option><option value="chat">聊天</option><option value="reasoning">推理</option><option value="coding">编程</option><option value="agent">Agent</option><option value="long_context">长上下文</option></select></label></div></div>
    <section class="catalog-tools panel">
      <label>管理员令牌<input v-model="adminToken" type="password" placeholder="X-Admin-Token" @change="saveAdminToken"></label>
      <button class="secondary" :disabled="catalogBusy" @click="startCreate">＋ 新增本地模型</button>
      <button class="primary" :disabled="catalogBusy" @click="syncModelScope">{{ catalogBusy ? '处理中…' : '获取最新 / 热门模型' }}</button>
      <div class="modelscope-search"><label>从 ModelScope 按名称获取<input v-model="modelScopeQuery" placeholder="例如 Qwen3-8B 或 owner/model" @keyup.enter="searchModelScope"></label><button class="secondary" :disabled="catalogBusy" @click="searchModelScope">搜索魔搭</button></div>
    </section>
    <p v-if="catalogNotice" class="catalog-notice">{{ catalogNotice }}</p>
    <section v-if="modelScopeResults.length" class="modelscope-results panel"><h3>ModelScope 搜索结果</h3><div><article v-for="remote in modelScopeResults" :key="remote.id"><span><strong>{{ remote.id }}</strong><small>{{ remote.license || 'unknown' }} · 下载 {{ remote.downloads.toLocaleString() }}</small></span><button class="secondary" :disabled="catalogBusy" @click="importModelScope(remote.id)">{{ catalogModels.some(model => model.releases.some(release => release.name === remote.id.split('/')[1])) ? '补充量化版本' : '添加' }}</button></article></div></section>
    <section v-if="showModelForm" class="model-editor panel"><div class="section-title"><div><span>MODEL EDITOR</span><h2>{{ editingModelId ? '编辑模型' : '新增本地模型' }}</h2></div><button class="link" @click="showModelForm = false">关闭</button></div><div class="model-form-grid">
      <label>模型名称<input v-model="modelForm.name"></label><label>仓库 ID<input v-model="modelForm.repo_id" placeholder="owner/model"></label><label>组织<input v-model="modelForm.organization"></label><label>厂商<input v-model="modelForm.vendor"></label>
      <label>参数量（B）<input v-model.number="modelForm.parameter_count_b" type="number" step="0.1"></label><label>许可证<input v-model="modelForm.license"></label><label>任务标签（逗号分隔）<input v-model="modelForm.task_tags"></label><label class="inline-check"><input v-model="modelForm.commercial_use" type="checkbox">允许商业使用</label>
      <label>模型架构<input v-model="modelForm.architecture"></label><label>最大上下文<input v-model.number="modelForm.max_context_length" type="number"></label><label>层数<input v-model.number="modelForm.num_hidden_layers" type="number"></label><label>Hidden Size<input v-model.number="modelForm.hidden_size" type="number"></label>
      <label>Attention Heads<input v-model.number="modelForm.num_attention_heads" type="number"></label><label>KV Heads<input v-model.number="modelForm.num_key_value_heads" type="number"></label><label>Head Dim<input v-model.number="modelForm.head_dim" type="number"></label><label>Intermediate Size<input v-model.number="modelForm.intermediate_size" type="number"></label>
      <label>专家数<input v-model.number="modelForm.num_experts" type="number"></label><label>每 Token 专家数<input v-model.number="modelForm.num_experts_per_token" type="number"></label><label>Artifact 格式<select v-model="modelForm.artifact_format"><option>safetensors</option><option>gguf</option></select></label><label>量化<select v-model="modelForm.quantization"><option>BF16</option><option>FP16</option><option>FP8</option><option>AWQ</option><option>GPTQ</option><option>Q4_K_M</option><option>Q5_K_M</option><option>Q6_K</option><option>Q8_0</option></select></label>
      <label>Artifact 大小 GiB<input v-model.number="modelForm.artifact_size_gib" type="number" step="0.01"></label><label>Artifact 文件名<input v-model="modelForm.artifact_filename"></label><label class="inline-check"><input v-model="modelForm.chat_template_available" type="checkbox">包含对话模板</label>
    </div><footer class="editor-actions"><button class="primary" :disabled="catalogBusy" @click="saveCatalogModel">保存模型</button></footer></section>
    <section class="catalog-layout">
      <div class="catalog-list panel"><button v-for="model in filteredModels" :key="model.id" class="model-row" :class="{ active: modelDetail?.id === model.id }" @click="openModel(model.id)"><span><strong>{{ model.name }}</strong><small>{{ model.organization }} · {{ (model.parameters / 1e9).toFixed(1) }}B · {{ model.license }}</small></span><span class="model-tags"><i v-for="task in model.tasks" :key="task">{{ task }}</i></span><b>›</b></button><p v-if="!filteredModels.length" class="empty">没有符合条件的模型</p></div>
      <aside class="model-detail panel">
        <div v-if="!modelDetail" class="empty">点击左侧模型查看目录详情</div>
        <template v-else><div class="model-detail-actions"><div class="eyebrow">MODEL DETAIL</div><span><button class="secondary" :disabled="catalogBusy" @click="startEdit">编辑</button><button class="danger" :disabled="catalogBusy" @click="deleteCatalogModel">删除</button></span></div><h2>{{ modelDetail.name }}</h2><p>{{ modelDetail.vendor }} / {{ modelDetail.organization }} · {{ (modelDetail.parameters / 1e9).toFixed(1) }}B {{ modelDetail.is_moe ? 'MoE' : 'Dense' }}</p><div class="model-facts"><span>许可证<strong>{{ modelDetail.license }}</strong></span><span>商业使用<strong>{{ modelDetail.commercial_use ? '允许' : '未确认' }}</strong></span><span>任务<strong>{{ modelDetail.tasks.join(' / ') }}</strong></span></div><section v-for="release in modelDetail.releases" :key="release.id" class="release"><h3>{{ release.name }}</h3><p>{{ release.architecture }} · 上下文 {{ release.max_context_length.toLocaleString() }} · 元数据 {{ release.metadata_confidence }}</p><div class="capabilities"><i>对话模板 {{ release.chat_template ? '✓' : '-' }}</i><i>工具调用 {{ release.tool_calling ? '✓' : '-' }}</i><i>Reasoning {{ release.reasoning ? '✓' : '-' }}</i></div><table><thead><tr><th>格式</th><th>量化</th><th>大小</th><th>来源</th></tr></thead><tbody><tr v-for="artifact in release.artifacts" :key="artifact.id"><td>{{ artifact.format }}</td><td>{{ artifact.quantization }}</td><td>{{ artifact.size_gib }} GiB</td><td>{{ artifact.official ? '官方' : artifact.source }}</td></tr></tbody></table><details class="file-index"><summary>仓库文件清单（{{ release.files.length }}）</summary><div><a v-for="file in release.files" :key="file.path" :href="file.source_url" target="_blank" rel="noreferrer"><span>{{ file.path }}</span><small>{{ file.size_bytes ? (file.size_bytes / 1024 / 1024).toFixed(1) + ' MiB' : '-' }}</small></a></div></details></section></template>
      </aside>
    </section>
    <p v-if="error" class="error">{{ error }}</p>
  </main>
  <main v-else>
    <section class="hero">
      <div><div class="eyebrow">DOMESTIC LLM GPU FIT</div><h1>选择 GPU<br>找到适合部署的模型</h1><p class="lede">推荐仅依据 GPU 型号、数量、显存和算力；内存与磁盘作为部署需求展示，不参与筛选。</p></div>
    </section>
    <section v-if="!result" class="panel form-panel">
      <div class="section-title"><div><span>GPU 配置</span><h2>填写 GPU，生成可部署方案</h2></div><label class="upload">导入 hardware.json<input type="file" accept=".json" @change="importHardware"></label></div>
      <div v-for="(gpu, index) in form.gpus" :key="index" class="gpu-card"><div class="hardware-picker"><div class="gpu-picker"><label>从本地规格库搜索</label><div class="picker-control"><input class="picker-input" :value="openPicker === index ? pickerQuery : pickerDisplay(gpu)" :placeholder="pickerDisplay(gpu) || '搜索型号 / 架构，如 4090、A100、Hopper'" @input="onPickerInput(index, $event)" @focus="openPicker = index; pickerQuery = ''" @keydown.esc="closePicker"><button class="picker-toggle" type="button" @click="togglePicker(index)">▾</button></div><div v-if="openPicker === index" class="picker-dropdown"><button type="button" class="picker-option manual" @click="chooseManual(index)">自定义 / 手工填写</button><template v-for="category in pickerCategories()" :key="category"><div class="picker-group">{{ category }}</div><button v-for="spec in pickerSpecsInCategory(category)" :key="spec.name" type="button" class="picker-option" :class="{active: spec.name === gpu.model}" @click="applyGpuSpecByName(index, spec.name)"><span>{{ spec.name }}</span><small>{{ spec.vram_gib }} GiB · {{ spec.architecture }}</small></button></template><p v-if="!pickerFiltered().length" class="picker-empty">无匹配的 GPU 规格</p></div></div><div v-if="openPicker === index" class="picker-backdrop" @click="closePicker"></div><span v-if="gpuSpecs.find(item => item.name === gpu.model)" class="spec-note">{{ gpuSpecs.find(item => item.name === gpu.model)?.architecture }} · BF16 {{ gpuSpecs.find(item => item.name === gpu.model)?.bf16_supported ? '✓' : '-' }} · FP8 {{ gpuSpecs.find(item => item.name === gpu.model)?.fp8_supported ? '✓' : '-' }} · FP4 {{ gpuSpecs.find(item => item.name === gpu.model)?.fp4_supported ? '✓' : '-' }}</span><button class="remove" title="删除 GPU" @click="form.gpus.splice(index, 1)">×</button></div><div class="gpu-fields"><label>型号（可修改）<input v-model="gpu.model"></label><label>数量（1–256）<input v-model.number="gpu.count" type="number" min="1" max="256"></label><label>单卡总显存 GiB<input v-model.number="gpu.vram_gib" type="number"></label><label>单卡当前可用显存 GiB<input v-model.number="gpu.free_vram_gib" type="number"></label><label>Compute Capability<input v-model.number="gpu.compute_capability" type="number" step="0.1"></label><label>单卡显存带宽 GB/s<input v-model.number="gpu.memory_bandwidth_gbps" type="number"></label></div><div class="group-total">此型号合计：<strong>{{ gpu.count }} 张</strong><strong>{{ gpu.vram_gib * gpu.count }} GiB 总显存</strong><strong>{{ gpu.free_vram_gib * gpu.count }} GiB 当前可用</strong><strong>{{ gpu.memory_bandwidth_gbps * gpu.count }} GB/s 理论聚合带宽</strong></div></div>
      <div class="aggregate-strip"><span>整机 GPU 汇总</span><strong>{{ gpuTotals.count }} 张</strong><strong>{{ gpuTotals.vram }} GiB 总显存</strong><strong>{{ gpuTotals.freeVram }} GiB 当前可用</strong><strong>{{ gpuTotals.bandwidth }} GB/s 理论聚合带宽</strong></div>
      <div class="topn-row"><label>返回方案数量 Top N<input v-model.number="form.top_n" type="number" min="1" max="20"></label><button class="secondary" :disabled="form.gpus.length >= 64" @click="addGpu">＋ 添加 GPU</button></div>
      <footer class="actions"><button class="link" @click="saveProfile">保存 GPU 配置</button><button class="primary" :disabled="loading || !validForm()" @click="submit">{{ loading ? '计算中…' : '生成推荐' }}</button></footer>
    </section>
    <section v-else class="results">
      <div class="result-head"><div><div class="eyebrow">RECOMMENDATION RESULT</div><h2>{{ result.recommendations.length }} 个稳定方案</h2><p>{{ result.estimation_notice }}</p></div><button class="secondary" @click="result = null">修改配置</button></div>
      <div class="version">目录 {{ result.catalog_version }} · 算法 {{ result.algorithm_version }} · 数据生成于 {{ new Date(result.catalog_generated_at).toLocaleString() }}</div>
      <p class="deploy-hint">最小系统内存和最小磁盘空间为部署前应准备的容量，不代表当前设备已满足。</p>
      <article v-for="(item, index) in result.recommendations" :key="item.artifact_id" class="recommendation" :class="{best: index === 0}">
        <div class="rank">{{ index + 1 }}</div><div class="recommend-main"><div class="recommend-title"><div><span v-if="index === 0" class="badge">最佳匹配</span><h3>{{ item.model }}</h3><p>{{ item.framework }} · {{ item.quantization }} · {{ parallelLabel(item.parallel.strategy, item.parallel.size) }}</p></div><div class="score"><strong>{{ item.score }}</strong><span>GPU 匹配分</span></div></div>
          <div class="stats"><div><span>逐卡显存</span><strong>{{ item.resources.per_gpu_required_gib }} GiB</strong></div><div><span>所需最小系统内存</span><strong>{{ item.resources.system_ram_required_gib }} GiB</strong></div><div><span>所需最小磁盘空间</span><strong>{{ item.resources.disk_required_gib }} GiB</strong></div><div><span>并行方案</span><strong>{{ parallelLabel(item.parallel.strategy, item.parallel.size) }}</strong></div><div><span>估算 Decode 速度</span><strong>{{ item.performance.decode_tokens_per_second[0] }}–{{ item.performance.decode_tokens_per_second[1] }} token/s</strong></div></div>
          <details><summary>计算明细与原因</summary><div class="detail-grid"><div><h4>推荐原因</h4><ul><li v-for="reason in item.reasons" :key="reason">{{ reason }}</li><li v-for="warning in item.warnings" :key="warning" class="warn">{{ warning }}</li></ul><p>资源：{{ item.resources.method }} / {{ item.resources.confidence }}</p><p>性能：{{ item.performance.evidence }} / {{ item.performance.confidence }}</p></div><div><h4>最终分计算</h4><p class="score-formula">GPU 匹配分 = 显存适配分 × {{ item.score_breakdown.weights.vram_fit * 100 }}% + 速度分 × {{ item.score_breakdown.weights.speed * 100 }}% + 并行分 × {{ item.score_breakdown.weights.parallel * 100 }}%</p><p class="score-equation">{{ scoreFormula(item) }}</p></div></div></details>
          <label class="compare"><input v-model="selected" type="checkbox" :value="index">加入对比</label></div>
      </article>
      <section v-if="compared.length > 1" class="panel"><h3>模型对比</h3><table><thead><tr><th>模型</th><th>方案</th><th>逐卡显存</th><th>所需最小系统内存</th><th>所需最小磁盘空间</th><th>并行方案</th><th>GPU 匹配分</th></tr></thead><tbody><tr v-for="item in compared" :key="item.model"><td>{{ item.model }}</td><td>{{ item.framework }}/{{ item.quantization }}</td><td>{{ item.resources.per_gpu_required_gib }} GiB</td><td>{{ item.resources.system_ram_required_gib }} GiB</td><td>{{ item.resources.disk_required_gib }} GiB</td><td>{{ parallelLabel(item.parallel.strategy, item.parallel.size) }}</td><td>{{ item.score }}</td></tr></tbody></table></section>
      <details class="excluded"><summary>{{ result.excluded.length }} 个模型被排除</summary><ul><li v-for="item in result.excluded" :key="item.model"><strong>{{ item.model }}</strong> - {{ item.reasons.join('；') }}</li></ul></details>
    </section>
    <p v-if="error" class="error">{{ error }}</p>
  </main>
</template>
