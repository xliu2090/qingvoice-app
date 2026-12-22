import http from "node:http";
import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 7860);
const OUT_DIR = path.join(__dirname, "out");
const DATA_DIR = "/tmp/qingvoice-data";
const VOICES_DIR = path.join(DATA_DIR, "voices");
const JOBS_DIR = path.join(DATA_DIR, "jobs");

const HF_TOKEN = () => (process.env.HF_TOKEN || "").trim();
const HF_DATASET = () => (process.env.HF_DATASET || "tiloyui/qingvoice-data").trim();
const TC_ID = () => (process.env.TENCENT_SECRET_ID || "").trim();
const TC_KEY = () => (process.env.TENCENT_SECRET_KEY || "").trim();
const MIMO_KEY = () => (process.env.MIMO_API_KEY || "").trim();

const noCacheHeaders = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

const mimeTypes = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
};

const speedFactors = {
  0.6: -2,
  0.8: -1,
  1: 0,
  1.2: 1,
  1.5: 2,
  2: 4,
  2.5: 6,
};

const mimoSpeedCues = {
  0.6: "请放慢语速，从容缓慢地朗读。",
  0.8: "语速稍微放慢一点。",
  1.2: "语速稍微加快一点。",
  1.5: "语速较快，节奏明快。",
  2: "语速很快，干脆利落。",
  2.5: "语速非常快。",
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function sha256Hex(str) {
  return crypto.createHash("sha256").update(str, "utf8").digest("hex");
}

function hmacSha256(key, val) {
  return crypto.createHmac("sha256", key).update(val, "utf8").digest();
}

function signTencent(body, secretId, secretKey) {
  const time = Math.floor(Date.now() / 1000);
  const date = new Date(time * 1000).toISOString().slice(0, 10);
  const scope = `${date}/tts/tc3_request`;
  const headers = "content-type;host;x-tc-action";
  const canonical = [
    "POST",
    "/",
    "",
    "content-type:application/json; charset=utf-8\nhost:tts.tencentcloudapi.com\nx-tc-action:texttovoice\n",
    headers,
    sha256Hex(body),
  ].join("\n");
  const message = ["TC3-HMAC-SHA256", String(time), scope, sha256Hex(canonical)].join("\n");
  const kDate = hmacSha256("TC3" + secretKey, date);
  const kService = hmacSha256(kDate, "tts");
  const kSigning = hmacSha256(kService, "tc3_request");
  const signature = crypto.createHmac("sha256", kSigning).update(message, "utf8").digest("hex");
  return {
    auth: `TC3-HMAC-SHA256 Credential=${secretId}/${scope}, SignedHeaders=${headers}, Signature=${signature}`,
    time,
  };
}

async function fetchWithRetry(url, init, maxRetries = 5) {
  let res;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const signal = init.signal || AbortSignal.timeout(180000);
    res = await fetch(url, { ...init, signal });
    if (res.status !== 429 && res.status !== 503 && res.status !== 502) {
      return res;
    }
    if (attempt < maxRetries) {
      const retryAfter = Number(res.headers.get("retry-after") || "0");
      const delayMs =
        retryAfter > 0 && retryAfter <= 15 ? retryAfter * 1000 : 2000 * (attempt + 1);
      await sleep(delayMs);
    }
  }
  return res;
}

// Global mutex for mimo-v2.5-tts-voiceclone (Xiaomi enforces concurrency = 1 per account)
let voiceCloneQueue = Promise.resolve();
function withVoiceCloneLock(fn) {
  const run = voiceCloneQueue.then(fn, fn);
  voiceCloneQueue = run.then(
    () => sleep(350),
    () => sleep(350),
  );
  return run;
}

function sendJson(res, obj, status = 200) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    ...noCacheHeaders,
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
  });
  res.end(body);
}

function sendError(res, message, status = 400) {
  sendJson(res, { message }, status);
}

function readBody(req, maxBytes = 14 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(Object.assign(new Error("单次请求过长"), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

// ---------- Persistent MiMo Voice Library (Local + Private HF Dataset Sync) ----------
let voiceIndexCache = null;
const voiceAudioCache = new Map();
let hfCommitChain = Promise.resolve();

async function ensureDirs() {
  await fsp.mkdir(VOICES_DIR, { recursive: true });
  await fsp.mkdir(JOBS_DIR, { recursive: true });
}

async function hfReadText(relPath) {
  const token = HF_TOKEN();
  const repo = HF_DATASET();
  if (!token || !repo) return null;
  const url = `https://huggingface.co/datasets/${repo}/resolve/main/${relPath}`;
  const res = await fetch(url, {
    headers: { Authorization: `Bearer ${token}` },
    signal: AbortSignal.timeout(30000),
  });
  if (!res.ok) return null;
  return await res.text();
}

function hfCommit(summary, ops) {
  const token = HF_TOKEN();
  const repo = HF_DATASET();
  if (!token || !repo) return Promise.resolve();
  hfCommitChain = hfCommitChain
    .then(async () => {
      const lines = [
        JSON.stringify({ key: "header", value: { summary } }),
        ...ops.map((op) => JSON.stringify(op)),
      ];
      const res = await fetch(
        `https://huggingface.co/api/datasets/${repo}/commit/main`,
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/x-ndjson",
          },
          body: lines.join("\n"),
          signal: AbortSignal.timeout(60000),
        },
      );
      if (!res.ok) {
        const txt = await res.text().catch(() => "");
        console.error("HF dataset commit failed:", res.status, txt.slice(0, 200));
      }
    })
    .catch((e) => console.error("HF commit error:", e));
  return hfCommitChain;
}

async function getVoiceIndex() {
  if (voiceIndexCache !== null) return voiceIndexCache;
  const localPath = path.join(VOICES_DIR, "index.json");
  try {
    const raw = await fsp.readFile(localPath, "utf8");
    const arr = JSON.parse(raw);
    if (Array.isArray(arr)) {
      voiceIndexCache = arr;
      return voiceIndexCache;
    }
  } catch {}
  try {
    const remote = await hfReadText("voices/index.json");
    if (remote) {
      const arr = JSON.parse(remote);
      if (Array.isArray(arr)) {
        voiceIndexCache = arr;
        await fsp.writeFile(localPath, JSON.stringify(arr), "utf8");
        return voiceIndexCache;
      }
    }
  } catch (e) {
    console.error("Load remote voice index failed:", e);
  }
  voiceIndexCache = [];
  return voiceIndexCache;
}

async function getVoiceAudioDataUri(id) {
  if (voiceAudioCache.has(id)) return voiceAudioCache.get(id);
  const localPath = path.join(VOICES_DIR, `audio_${id}.txt`);
  try {
    const raw = await fsp.readFile(localPath, "utf8");
    if (raw) {
      voiceAudioCache.set(id, raw);
      return raw;
    }
  } catch {}
  try {
    const remote = await hfReadText(`voices/audio_${id}.txt`);
    if (remote) {
      voiceAudioCache.set(id, remote);
      await fsp.writeFile(localPath, remote, "utf8");
      return remote;
    }
  } catch (e) {
    console.error("Load remote voice audio failed:", id, e);
  }
  return null;
}

async function saveVoiceToStore(meta, dataUri) {
  const list = await getVoiceIndex();
  const next = [meta, ...list.filter((v) => v.id !== meta.id)].slice(0, 100);
  voiceIndexCache = next;
  voiceAudioCache.set(meta.id, dataUri);
  await fsp.writeFile(path.join(VOICES_DIR, "index.json"), JSON.stringify(next), "utf8");
  await fsp.writeFile(path.join(VOICES_DIR, `audio_${meta.id}.txt`), dataUri, "utf8");
  await hfCommit(`Add voice ${meta.name} (${meta.id})`, [
    {
      key: "file",
      value: {
        content: Buffer.from(JSON.stringify(next), "utf8").toString("base64"),
        path: "voices/index.json",
        encoding: "base64",
      },
    },
    {
      key: "file",
      value: {
        content: Buffer.from(dataUri, "utf8").toString("base64"),
        path: `voices/audio_${meta.id}.txt`,
        encoding: "base64",
      },
    },
  ]);
  return next;
}

async function deleteVoiceFromStore(id) {
  const list = await getVoiceIndex();
  const next = list.filter((v) => v.id !== id);
  voiceIndexCache = next;
  voiceAudioCache.delete(id);
  await fsp.rm(path.join(VOICES_DIR, `audio_${id}.txt`), { force: true });
  await fsp.writeFile(path.join(VOICES_DIR, "index.json"), JSON.stringify(next), "utf8");
  await hfCommit(`Delete voice ${id}`, [
    {
      key: "file",
      value: {
        content: Buffer.from(JSON.stringify(next), "utf8").toString("base64"),
        path: "voices/index.json",
        encoding: "base64",
      },
    },
    {
      key: "deletedFile",
      value: { path: `voices/audio_${id}.txt` },
    },
  ]);
  return next;
}

// ---------- Direct /api/audio Handler ----------
async function handleAudio(req, res) {
  if (req.method === "GET") {
    return sendJson(res, {
      tc: !!(TC_ID() && TC_KEY()),
      mimo: !!MIMO_KEY(),
    });
  }
  if (req.method !== "POST") return sendError(res, "Method Not Allowed", 405);
  try {
    const raw = await readBody(req, 512 * 1024);
    const x = JSON.parse(raw);

    if (x.provider === "tc") {
      if (typeof x.body !== "string" || x.body.length > 8000) {
        return sendError(res, "请检查腾讯云请求内容");
      }
      const payload = JSON.parse(x.body);
      if (!payload.Text || !payload.SessionId || !["pcm", "mp3"].includes(payload.Codec)) {
        return sendError(res, "合成参数不完整");
      }
      let auth = x.auth;
      let time = x.time;
      if (x.useDefault) {
        if (!TC_ID() || !TC_KEY()) return sendError(res, "服务端未配置腾讯云默认密钥");
        const signed = signTencent(x.body, TC_ID(), TC_KEY());
        auth = signed.auth;
        time = signed.time;
      }
      const up = await fetchWithRetry("https://tts.tencentcloudapi.com/", {
        method: "POST",
        body: x.body,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "X-TC-Action": "TextToVoice",
          "X-TC-Version": "2019-08-23",
          "X-TC-Timestamp": String(time),
          Authorization: auth,
        },
      });
      const rawText = await up.text();
      let parsed;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        return sendError(res, `腾讯云返回异常 (${up.status})`, 502);
      }
      const data = parsed?.Response;
      if (!data?.Audio) {
        return sendError(
          res,
          data?.Error?.Code
            ? `腾讯云 · ${data.Error.Code} ${String(data.Error.Message || "").slice(0, 220)}`
            : "腾讯云未返回音频",
          422,
        );
      }
      res.writeHead(200, {
        ...noCacheHeaders,
        "Content-Type": "text/plain; charset=ascii",
        "X-Audio-Encoding": "base64",
      });
      return res.end(data.Audio);
    }

    if (x.provider === "mimo") {
      const apiKey = x.useDefault ? MIMO_KEY() : String(x.key || "").trim();
      if (!apiKey) return sendError(res, "服务端未配置小米 MiMo 默认密钥");
      const body = x.body || {};
      let model = body.model;
      const messages = body.messages;
      const audio = body.audio || {};
      const stream = !!body.stream;
      const customVoiceId = typeof body.customVoiceId === "string" ? body.customVoiceId.trim() : "";
      let resolvedVoice = typeof audio.voice === "string" ? audio.voice.trim() : "";

      if (customVoiceId) {
        if (!/^mv_[a-z0-9_-]{4,40}$/.test(customVoiceId)) {
          return sendError(res, "自定义音色 ID 格式无效");
        }
        const dataUri = await getVoiceAudioDataUri(customVoiceId);
        if (!dataUri) return sendError(res, "该自制音色不存在或已被删除", 404);
        model = "mimo-v2.5-tts-voiceclone";
        resolvedVoice = dataUri;
      }

      if (
        !["mimo-v2.5-tts", "mimo-v2.5-tts-voiceclone"].includes(model) ||
        !Array.isArray(messages) ||
        !messages.length ||
        !["pcm16", "pcm", "mp3", "wav"].includes(audio.format) ||
        !resolvedVoice
      ) {
        return sendError(res, "请检查小米 MiMo 模型、音色和文稿参数");
      }

      const safeMessages = messages.slice(0, 4).map((m) => ({
        role: m?.role === "user" ? "user" : "assistant",
        content: String(m?.content || "").slice(0, 4000),
      }));

      const up = await fetchWithRetry("https://api.xiaomimimo.com/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: "Bearer " + apiKey,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model,
          stream,
          messages: safeMessages,
          audio: { format: audio.format, voice: resolvedVoice },
        }),
      });
      if (!up.ok) {
        if (up.status === 429) {
          return sendError(res, "小米 MiMo 当前请求繁忙 (429)，已自动重试仍被限流，请稍后再试。", 429);
        }
        const rawErr = await up.text().catch(() => "");
        let msg = "";
        try {
          const p = JSON.parse(rawErr);
          msg = p?.error?.message || p?.message || "";
        } catch {}
        return sendError(res, "小米 MiMo · " + (msg || `请求失败 (${up.status})`).slice(0, 220), 422);
      }
      if (stream && up.body) {
        res.writeHead(200, {
          ...noCacheHeaders,
          "Content-Type": "text/event-stream; charset=utf-8",
        });
        for await (const chunk of up.body) {
          res.write(chunk);
        }
        return res.end();
      }
      const rawText = await up.text();
      const parsed = JSON.parse(rawText);
      const b64 = parsed?.choices?.[0]?.message?.audio?.data;
      if (!b64) return sendError(res, "小米 MiMo 未返回音频数据", 422);
      res.writeHead(200, {
        ...noCacheHeaders,
        "Content-Type": "text/plain; charset=ascii",
        "X-Audio-Encoding": "base64",
      });
      return res.end(b64);
    }

    if (x.provider === "ali") {
      if (
        !/^[a-zA-Z0-9-]{1,63}\.cn-beijing\.maas\.aliyuncs\.com$/.test(x.host) ||
        !/^[-a-zA-Z0-9_.]{6,256}$/.test(x.key)
      ) {
        return sendError(res, "请检查北京地域的 API Host 和 API Key");
      }
      const up = await fetch(
        "https://" + x.host + "/api/v1/services/audio/tts/SpeechSynthesizer",
        {
          method: "POST",
          headers: {
            Authorization: "Bearer " + x.key,
            "Content-Type": "application/json",
            "X-DashScope-SSE": "enable",
          },
          body: JSON.stringify(x.body),
          signal: AbortSignal.timeout(180000),
        },
      );
      if (!up.ok || up.headers.get("content-type")?.includes("application/json")) {
        const info = await up.json().catch(() => ({}));
        return sendError(
          res,
          `百炼 · ${info.code || up.status} ${String(info.message || "合成失败").slice(0, 200)}`,
          422,
        );
      }
      res.writeHead(200, { ...noCacheHeaders, "Content-Type": "text/event-stream" });
      for await (const chunk of up.body) res.write(chunk);
      return res.end();
    }

    return sendError(res, "请选择合成服务");
  } catch (e) {
    return sendError(res, e.message || "合成请求异常", e.status || 502);
  }
}

// ---------- /api/mimo-voices & /api/mimo-voices/design ----------
async function handleMimoVoices(req, res, url) {
  if (url.pathname === "/api/mimo-voices/design") {
    if (req.method !== "POST") return sendError(res, "Method Not Allowed", 405);
    try {
      const x = JSON.parse(await readBody(req, 256 * 1024));
      const apiKey = (x.key || "").trim() || MIMO_KEY();
      if (!apiKey) return sendError(res, "未配置小米 MiMo 密钥");
      const prompt = String(x.prompt || "").trim().slice(0, 1024);
      const text = String(x.text || "").trim().slice(0, 600);
      const optimize = x.optimize === true || !text;
      if (!prompt) return sendError(res, "请填写音色描述（Prompt）。");
      const messages = [{ role: "user", content: prompt }];
      if (text) messages.push({ role: "assistant", content: text });
      const up = await fetchWithRetry("https://api.xiaomimimo.com/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: "Bearer " + apiKey,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "mimo-v2.5-tts-voicedesign",
          messages,
          audio: {
            format: "mp3",
            ...(optimize ? { optimize_text_preview: true } : {}),
          },
        }),
      });
      const rawText = await up.text();
      if (!up.ok) {
        if (up.status === 429) {
          return sendError(res, "小米 VoiceDesign 当前繁忙 (429)，已自动重试仍被限流，请稍后再试。", 429);
        }
        let msg = "";
        try {
          const p = JSON.parse(rawText);
          msg = p?.error?.message || p?.message || "";
        } catch {}
        return sendError(res, "小米 VoiceDesign · " + (msg || `生成失败 (${up.status})`).slice(0, 220), 422);
      }
      const parsed = JSON.parse(rawText);
      const audioB64 = parsed?.choices?.[0]?.message?.audio?.data;
      if (!audioB64) return sendError(res, "小米 VoiceDesign 未返回样音", 422);
      const finalText = parsed?.choices?.[0]?.message?.final_text_preview || text || "";
      return sendJson(res, { audioB64, mime: "audio/mpeg", finalText });
    } catch (e) {
      return sendError(res, e.message || "音色设计失败", 502);
    }
  }

  if (req.method === "GET") {
    const sampleId = (url.searchParams.get("sample") || "").trim();
    if (sampleId) {
      if (!/^mv_[a-z0-9_-]{4,40}$/.test(sampleId)) return sendError(res, "音色 ID 无效", 400);
      const dataUri = await getVoiceAudioDataUri(sampleId);
      if (!dataUri) return sendError(res, "样音不存在", 404);
      const comma = dataUri.indexOf(",");
      const mime = dataUri.slice(5, comma).split(";")[0] || "audio/mpeg";
      const b64 = dataUri.slice(comma + 1);
      res.writeHead(200, {
        "Cache-Control": "public, max-age=86400",
        "X-Content-Type-Options": "nosniff",
        "Content-Type": "text/plain; charset=ascii",
        "X-Audio-Encoding": "base64",
        "X-Audio-Mime": mime,
      });
      return res.end(b64);
    }
    const voices = await getVoiceIndex();
    return sendJson(res, { voices });
  }

  if (req.method === "POST") {
    try {
      const x = JSON.parse(await readBody(req, 13 * 1024 * 1024));
      const name = String(x.name || "").trim().slice(0, 32);
      const gender = ["女", "男", "童", "自定"].includes(x.gender) ? x.gender : "自定";
      const lang = ["中/英", "中文", "英文"].includes(x.lang) ? x.lang : "中/英";
      const prompt = String(x.prompt || "").trim().slice(0, 1024);
      const previewText = String(x.previewText || "").trim().slice(0, 600);
      const source = x.source === "voiceclone" ? "voiceclone" : "voicedesign";
      const rawMime = String(x.mime || "audio/mpeg").toLowerCase();
      const mime =
        rawMime === "audio/wav" || rawMime === "audio/x-wav"
          ? "audio/wav"
          : rawMime === "audio/mpeg" || rawMime === "audio/mp3"
            ? "audio/mpeg"
            : "";
      const audioB64 = String(x.audioB64 || "").replace(/\s+/g, "");
      if (!name) return sendError(res, "请填写音色名称");
      if (!mime) return sendError(res, "仅支持 MP3 或 WAV 格式的参考音频");
      if (!audioB64 || audioB64.length < 100) return sendError(res, "请先生成或上传参考样音");
      if (audioB64.length > 10 * 1024 * 1024) {
        return sendError(res, "参考音频编码后超过 10 MB 上限");
      }
      const id =
        "mv_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 7);
      const meta = {
        id,
        name,
        gender,
        lang,
        prompt,
        source,
        mime,
        previewText,
        createdAt: Date.now(),
      };
      const voices = await saveVoiceToStore(meta, `data:${mime};base64,${audioB64}`);
      return sendJson(res, { voice: meta, voices });
    } catch (e) {
      return sendError(res, e.message || "保存音色失败", e.status || 500);
    }
  }

  if (req.method === "DELETE") {
    const id = (url.searchParams.get("id") || "").trim();
    if (!/^mv_[a-z0-9_-]{4,40}$/.test(id)) return sendError(res, "音色 ID 无效", 400);
    const voices = await deleteVoiceFromStore(id);
    return sendJson(res, { voices });
  }

  return sendError(res, "Method Not Allowed", 405);
}

// ---------- True Unlimited-Runtime Background Jobs (/api/jobs) ----------
const jobs = new Map();

function buildWavHeader(dataBytes, sampleRate) {
  const buf = Buffer.alloc(44);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE((dataBytes + 36) >>> 0, 4);
  buf.write("WAVEfmt ", 8, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate >>> 0, 24);
  buf.writeUInt32LE((sampleRate * 2) >>> 0, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes >>> 0, 40);
  return buf;
}

function pipeFileToRes(filePath, res) {
  return new Promise((resolve, reject) => {
    if (res.destroyed || res.writableEnded) return resolve();
    const rs = fs.createReadStream(filePath);
    const cleanup = () => {
      rs.removeAllListeners();
      res.off("close", onClose);
      res.off("error", onErr);
    };
    const onClose = () => {
      rs.destroy();
      cleanup();
      resolve();
    };
    const onErr = (err) => {
      rs.destroy();
      cleanup();
      reject(err);
    };
    res.on("close", onClose);
    res.on("error", onErr);
    rs.on("error", (err) => {
      cleanup();
      reject(err);
    });
    rs.on("data", (chunk) => {
      if (res.destroyed || res.writableEnded) {
        rs.destroy();
        return;
      }
      if (!res.write(chunk)) {
        rs.pause();
        res.once("drain", () => {
          if (!rs.destroyed) rs.resume();
        });
      }
    });
    rs.on("end", () => {
      cleanup();
      resolve();
    });
  });
}

function cleanupOldJobs() {
  const cutoff = Date.now() - 24 * 60 * 60 * 1000;
  const finished = [];
  for (const [id, job] of jobs) {
    if (job.updatedAt < cutoff) {
      job.cancelled = true;
      jobs.delete(id);
      void fsp.rm(path.join(JOBS_DIR, id), { recursive: true, force: true });
    } else if (job.status !== "running") {
      finished.push([id, job]);
    }
  }
  if (finished.length > 0) {
    finished.sort((a, b) => b[1].updatedAt - a[1].updatedAt);
    let keptBytes = 0;
    const MAX_FINISHED_BYTES = 500 * 1024 * 1024;
    for (let i = 0; i < finished.length; i++) {
      const [id, job] = finished[i];
      const sz = job.totalBytes || 0;
      if (i > 0 && (i >= 15 || keptBytes + sz > MAX_FINISHED_BYTES)) {
        job.cancelled = true;
        jobs.delete(id);
        void fsp.rm(path.join(JOBS_DIR, id), { recursive: true, force: true });
      } else {
        keptBytes += sz;
      }
    }
  }
}
setInterval(cleanupOldJobs, 30 * 60 * 1000).unref();

async function synthesizeJobChunk(job, text, signal) {
  const p = job.p;
  if (job.provider === "tc") {
    if (!TC_ID() || !TC_KEY()) throw new Error("服务端未配置腾讯云默认密钥");
    const bodyText = JSON.stringify({
      Text: text,
      VoiceType: Number(p.voice),
      SessionId: crypto.randomUUID(),
      ModelType: 1,
      Volume: p.volume ?? 0,
      Speed: speedFactors[p.speed] ?? 0,
      PrimaryLanguage: p.language === "en" ? 2 : 1,
      SampleRate: job.rate,
      Codec: p.mode === "wav" ? "pcm" : "mp3",
    });
    const signed = signTencent(bodyText, TC_ID(), TC_KEY());
    const up = await fetchWithRetry("https://tts.tencentcloudapi.com/", {
      method: "POST",
      body: bodyText,
      signal,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "X-TC-Action": "TextToVoice",
        "X-TC-Version": "2019-08-23",
        "X-TC-Timestamp": String(signed.time),
        Authorization: signed.auth,
      },
    });
    const rawText = await up.text();
    const parsed = JSON.parse(rawText);
    const data = parsed?.Response;
    if (!data?.Audio) {
      throw new Error(
        data?.Error?.Code
          ? `腾讯云 · ${data.Error.Code} ${String(data.Error.Message || "").slice(0, 180)}`
          : "腾讯云未返回音频",
      );
    }
    return data.Audio;
  }

  // Xiaomi MiMo (unlimited wall-clock time!)
  if (!MIMO_KEY()) throw new Error("服务端未配置小米 MiMo 默认密钥");
  const isCustom = p.voice.startsWith("mv_");
  let resolvedVoice = p.voice;
  if (isCustom) {
    const dataUri = await getVoiceAudioDataUri(p.voice);
    if (!dataUri) throw new Error("该自制音色不存在或已被删除");
    resolvedVoice = dataUri;
  }
  const cues = [];
  const customInst = (p.instruction || "").trim();
  if (customInst) cues.push(customInst);
  else if (p.style && p.style !== "自然" && (p.style !== "唱歌" || isCustom)) {
    cues.push("请用" + p.style + "的语气朗读。");
  }
  if (p.speed !== 1 && mimoSpeedCues[p.speed]) cues.push(mimoSpeedCues[p.speed]);
  const assistantText =
    !isCustom && !customInst && p.style === "唱歌" && !/^[(\[（]/.test(text.trim())
      ? "(唱歌)" + text
      : text;
  const messages = [
    ...(cues.length ? [{ role: "user", content: cues.join(" ") }] : []),
    { role: "assistant", content: assistantText },
  ];
  const doFetch = () =>
    fetchWithRetry("https://api.xiaomimimo.com/v1/chat/completions", {
      method: "POST",
      signal,
      headers: {
        Authorization: "Bearer " + MIMO_KEY(),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: isCustom ? "mimo-v2.5-tts-voiceclone" : "mimo-v2.5-tts",
        stream: false,
        messages,
        audio: {
          format: p.mode === "wav" ? "pcm16" : "mp3",
          voice: resolvedVoice,
        },
      }),
    });
  const up = isCustom ? await withVoiceCloneLock(doFetch) : await doFetch();
  const rawText = await up.text();
  if (!up.ok) {
    if (up.status === 429) {
      throw new Error("小米 MiMo 当前并发较高 (429)，已自动重试仍被限流，请稍后再试。");
    }
    let msg = "";
    try {
      const parsed = JSON.parse(rawText);
      msg = parsed?.error?.message || parsed?.message || "";
    } catch {}
    throw new Error("小米 MiMo · " + (msg || `请求失败 (${up.status})`).slice(0, 200));
  }
  const parsed = JSON.parse(rawText);
  const b64 = parsed?.choices?.[0]?.message?.audio?.data;
  if (!b64) throw new Error("小米 MiMo 未返回音频数据");
  return b64;
}

async function runJobUnlimited(job) {
  const jobDir = path.join(JOBS_DIR, job.id);
  await fsp.mkdir(jobDir, { recursive: true });
  const ready = new Set();

  const runChunk = async (idx, staggerMs = 0) => {
    if (staggerMs > 0) await sleep(staggerMs);
    if (job.cancelled || job.status === "error") return;
    const b64 = await synthesizeJobChunk(job, job.pieces[idx], job.ctrl.signal);
    if (job.cancelled) return;
    const raw = Buffer.from(b64, "base64");
    await fsp.writeFile(path.join(jobDir, `c_${idx}.bin`), raw);
    job.chunkSizes[idx] = raw.byteLength;
    job.totalBytes = job.chunkSizes.reduce((acc, n) => acc + n, 0);
    ready.add(idx);
    while (ready.has(job.done)) job.done++;
    job.updatedAt = Date.now();
    if (job.done >= job.total) {
      job.status = "done";
      cleanupOldJobs();
    }
  };

  try {
    let nextIdx = 0;
    const isVoiceClone =
      job.provider === "mimo" && String(job.p?.voice || "").startsWith("mv_");
    // Xiaomi enforces concurrency=1 for mimo-v2.5-tts-voiceclone; only run chunks 0 & 1 concurrently for Tencent & official MiMo presets
    if (!isVoiceClone && job.total >= 2) {
      const tasks = [runChunk(0, 0), runChunk(1, 150)];
      nextIdx = 2;
      const results = await Promise.allSettled(tasks);
      const rejected = results.find((r) => r.status === "rejected");
      if (rejected) throw rejected.reason;
    }
    for (let i = nextIdx; i < job.total; i++) {
      if (job.cancelled) return;
      if (job.provider === "mimo" && i > 0) await sleep(350);
      await runChunk(i, 0);
    }
    if (!job.cancelled) {
      job.done = job.total;
      job.status = "done";
      job.updatedAt = Date.now();
    }
  } catch (e) {
    if (job.cancelled) return;
    job.status = "error";
    job.error = e instanceof Error ? e.message : "后台合成失败";
    job.updatedAt = Date.now();
  }
}

async function handleJobs(req, res, url) {
  if (req.method === "GET") {
    const id = (url.searchParams.get("id") || "").trim();
    if (!/^job_[a-z0-9_-]{4,40}$/.test(id)) return sendError(res, "任务 ID 无效", 400);
    const job = jobs.get(id);
    if (!job) return sendError(res, "任务不存在或已过期", 404);

    const chunkParam = url.searchParams.get("chunk");
    if (chunkParam !== null) {
      const idx = Number(chunkParam);
      if (!Number.isInteger(idx) || idx < 0 || idx >= job.total) {
        return sendError(res, "分段编号无效", 400);
      }
      const binPath = path.join(JOBS_DIR, id, `c_${idx}.bin`);
      try {
        const raw = await fsp.readFile(binPath);
        res.writeHead(200, {
          "Cache-Control": "public, max-age=86400",
          "X-Content-Type-Options": "nosniff",
          "Content-Type": "application/octet-stream",
          "Content-Length": String(raw.byteLength),
        });
        return res.end(raw);
      } catch {
        return sendError(res, "分段尚未就绪", 404);
      }
    }

    if (url.searchParams.get("file") === "1") {
      if (job.status !== "done") {
        return sendError(res, "任务尚未完成", 409);
      }
      const jobDir = path.join(JOBS_DIR, id);
      let totalBytes = 0;
      const paths = [];
      try {
        for (let i = 0; i < job.total; i++) {
          const fp = path.join(jobDir, `c_${i}.bin`);
          const st = await fsp.stat(fp);
          totalBytes += st.size;
          paths.push(fp);
        }
      } catch {
        return sendError(res, "成品音频文件已过期或损坏", 404);
      }
      if (!totalBytes) return sendError(res, "音频数据为空", 404);
      const isWav = job.mime === "audio/wav";
      const contentLength = isWav ? 44 + totalBytes : totalBytes;
      const ext = isWav ? "wav" : "mp3";
      const safeName = encodeURIComponent(
        `轻声配音-${(job.voiceName || "音频").replace(/[\\/:*?"<>|]/g, "")}.${ext}`,
      );
      res.writeHead(200, {
        "Content-Type": job.mime,
        "Content-Length": String(contentLength),
        "Content-Disposition": `attachment; filename="qingvoice.${ext}"; filename*=UTF-8''${safeName}`,
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      });
      try {
        if (isWav) {
          res.write(buildWavHeader(totalBytes, job.rate));
        }
        for (const fp of paths) {
          if (res.destroyed || res.writableEnded) return;
          await pipeFileToRes(fp, res);
        }
        if (!res.destroyed && !res.writableEnded) res.end();
      } catch {
        if (!res.destroyed && !res.writableEnded) res.destroy();
      }
      return;
    }

    const includeFull = url.searchParams.get("full") === "1" || job.status === "done";
    return sendJson(res, {
      job: {
        id: job.id,
        provider: job.provider,
        voiceName: job.voiceName,
        ...(includeFull ? { script: job.script, p: job.p } : {}),
        total: job.total,
        done: job.done,
        totalBytes: job.totalBytes || 0,
        status: job.status,
        error: job.error,
        mime: job.mime,
        rate: job.rate,
      },
    });
  }

  if (req.method === "POST") {
    try {
      const x = JSON.parse(await readBody(req, 2 * 1024 * 1024));
      const provider = x.provider === "mimo" ? "mimo" : x.provider === "tc" ? "tc" : "";
      if (!provider) return sendError(res, "该引擎不支持后台任务");
      const pieces = Array.isArray(x.pieces)
        ? x.pieces.map((s) => String(s || "").trim()).filter(Boolean)
        : [];
      if (!pieces.length || pieces.length > 600) {
        return sendError(res, "文稿分段无效或超过上限（600 段）");
      }
      const p = x.p || {};
      const rate =
        provider === "mimo"
          ? 24000
          : p.model === 3 && Number(p.hz) > 16000
            ? 16000
            : Number(p.hz) || 24000;
      const id =
        "job_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 7);
      const job = {
        id,
        provider,
        voiceName: String(x.voiceName || "").slice(0, 48),
        script: String(x.script || "").slice(0, 120000),
        p: {
          model: Number(p.model) || 0,
          voice: String(p.voice || ""),
          speed: Number(p.speed) || 1,
          style: String(p.style || "自然"),
          language: String(p.language || "zh"),
          mode: p.mode === "mp3" ? "mp3" : "wav",
          volume: Number(p.volume) || 0,
          instruction: String(p.instruction || "").slice(0, 300),
          hz: rate,
        },
        pieces,
        chunkSizes: new Array(pieces.length).fill(0),
        totalBytes: 0,
        total: pieces.length,
        done: 0,
        status: "running",
        error: "",
        mime: p.mode === "mp3" ? "audio/mpeg" : "audio/wav",
        rate,
        cancelled: false,
        ctrl: new AbortController(),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      };
      jobs.set(id, job);
      void runJobUnlimited(job);
      return sendJson(res, {
        job: {
          id: job.id,
          total: job.total,
          done: 0,
          totalBytes: 0,
          status: job.status,
          mime: job.mime,
          rate: job.rate,
        },
      });
    } catch (e) {
      return sendError(res, e.message || "创建后台任务失败", 500);
    }
  }

  if (req.method === "DELETE") {
    const id = (url.searchParams.get("id") || "").trim();
    const job = jobs.get(id);
    if (job) {
      job.cancelled = true;
      job.ctrl.abort();
      jobs.delete(id);
      void fsp.rm(path.join(JOBS_DIR, id), { recursive: true, force: true });
    }
    return sendJson(res, { ok: true });
  }

  return sendError(res, "Method Not Allowed", 405);
}

// ---------- Static File Serving (Next.js out/) ----------
async function serveStatic(res, pathname) {
  const clean = pathname === "/" ? "/index.html" : pathname;
  const target = path.normalize(path.join(OUT_DIR, clean));
  if (!target.startsWith(OUT_DIR)) {
    res.writeHead(403);
    return res.end("Forbidden");
  }
  let filePath = target;
  try {
    const st = await fsp.stat(filePath);
    if (st.isDirectory()) filePath = path.join(filePath, "index.html");
  } catch {
    filePath = path.join(OUT_DIR, "index.html");
  }
  try {
    const ext = path.extname(filePath).toLowerCase();
    const isHashed = clean.startsWith("/_next/static/");
    const data = await fsp.readFile(filePath);
    res.writeHead(200, {
      "Content-Type": mimeTypes[ext] || "application/octet-stream",
      "Content-Length": data.length,
      "Cache-Control": isHashed ? "public, max-age=31536000, immutable" : "no-cache",
    });
    return res.end(data);
  } catch {
    res.writeHead(404);
    return res.end("Not Found");
  }
}

await ensureDirs();
void getVoiceIndex().catch(() => {});

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
  if (url.pathname === "/health") {
    res.writeHead(200, { "Content-Type": "text/plain" });
    return res.end("ok v3");
  }
  if (url.pathname === "/api/audio") {
    return handleAudio(req, res);
  }
  if (url.pathname === "/api/mimo-voices" || url.pathname === "/api/mimo-voices/design") {
    return handleMimoVoices(req, res, url);
  }
  if (url.pathname === "/api/jobs") {
    return handleJobs(req, res, url);
  }
  return serveStatic(res, url.pathname);
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`QingVoice server listening on 0.0.0.0:${PORT}`);
});
