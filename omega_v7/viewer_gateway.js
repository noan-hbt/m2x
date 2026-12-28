// Zero-dependency Node.js HTTP + WebSocket + SSE reverse proxy for the unified M2X
// live viewer (supports prismarine-viewer Socket.IO WebSockets + live SSE push!).
// Listens on:
//   - 127.0.0.1:8766 (local SSH tunnel: full access incl. POST /chat)
//   - 127.0.0.1:8768 (public HTTPS: read-only, POST /chat -> 403 unless X-Chat-Key)
const fs = require('fs')
const http = require('http')
const net = require('net')
const path = require('path')

const HTML_PATH = path.join(__dirname, 'live_viewer.html')
const TAP_HOST = '127.0.0.1'
const TAP_PORT = parseInt(process.env.M2X_VIEWER_TAP_PORT || '8767', 10)
const DASH_PORT = parseInt(process.env.M2X_DASH_PORT || '8765', 10)
const LOCAL_PORT = parseInt(process.env.M2X_LOCAL_VIEWER_PORT || '8766', 10)
const PUBLIC_PORT = parseInt(process.env.M2X_PUBLIC_VIEWER_PORT || '8768', 10)
const CHAT_KEY_FILE = process.env.M2X_CHAT_KEY_FILE || '/opt/m2x_live/public_chat_key.txt'

let chatKey = ''
try { chatKey = fs.readFileSync(CHAT_KEY_FILE, 'utf8').trim() } catch {}

// Shared loopback hub: polls dash/tap ONCE regardless of viewer count, and pushes
// changes immediately to all connected SSE clients (`GET /stream`).
const sseClients = new Set()
let evSeq = 0
let evRing = []
let lastWorldJson = ''
let lastWorldObj = null
let lastVoxelsJson = ''
let lastVoxFetchAt = 0
let evInFlight = false
let worldInFlight = false
let hubTimer = null
let pingTimer = null

function fetchJsonLocal (port, reqPath, timeoutMs = 1500) {
  return new Promise((resolve, reject) => {
    const req = http.get({ hostname: TAP_HOST, port, path: reqPath, timeout: timeoutMs }, res => {
      let body = ''
      res.setEncoding('utf8')
      res.on('data', ch => { body += ch })
      res.on('end', () => {
        if (res.statusCode && res.statusCode >= 400) return reject(new Error(`http ${res.statusCode}`))
        try { resolve(JSON.parse(body)) } catch (e) { reject(e) }
      })
    })
    req.on('timeout', () => { req.destroy(new Error('timeout')) })
    req.on('error', reject)
  })
}

function broadcast (event, dataStr) {
  if (!sseClients.size) return
  const msg = `event: ${event}\ndata: ${dataStr}\n\n`
  for (const res of sseClients) {
    try { res.write(msg) } catch { sseClients.delete(res) }
  }
}

const TARGET_SNIPPET = 'if(t.y>0&&s&&(h.target.set(t.x,t.y,t.z),u.camera.position.set(t.x,t.y+20,t.z+20),h.update(),s=!1),i){e||(e=new a("1.16.4","player",u.scene).mesh,u.scene.add(e)),new n.Tween(e.position).to({x:t.x,y:t.y,z:t.z},50).start();const i=(r-e.rotation.y)%(2*Math.PI),o=2*i%(2*Math.PI)-i;new n.Tween(e.rotation).to({y:e.rotation.y+o},50).start()}'

const REPLACEMENT_SNIPPET = `if(!window.__m2xInit){window.__m2xInit=1;window.__m2xFollow=!0;window.__m2xLast=null;window.addEventListener("message",(m=>{const d=m&&m.data;if(!d)return;if(d.m2x==="follow")window.__m2xFollow=!!d.on;if(d.m2x==="recenter"&&window.__m2xLast&&h){const p=window.__m2xLast;h.target.set(p.x,p.y+1,p.z);u.camera.position.set(p.x+8,p.y+6,p.z+8);h.update()}}))}
if(t.y>-64&&s&&h){h.target.set(t.x,t.y+1,t.z);u.camera.position.set(t.x+8,t.y+6,t.z+8);h.update();s=!1}
if(window.__m2xFollow&&h&&window.__m2xLast){const dx=t.x-window.__m2xLast.x,dy=t.y-window.__m2xLast.y,dz=t.z-window.__m2xLast.z;if(Math.abs(dx)+Math.abs(dy)+Math.abs(dz)<30){h.target.x+=dx;h.target.y+=dy;h.target.z+=dz;u.camera.position.x+=dx;u.camera.position.y+=dy;u.camera.position.z+=dz}}
window.__m2xLast={x:t.x,y:t.y,z:t.z};
if(i){if(!e){e=new a("1.16.4","player",u.scene).mesh;const rg=new THREE.RingGeometry(0.55,0.82,28);rg.rotateX(-Math.PI/2);const rm=new THREE.MeshBasicMaterial({color:62975,side:THREE.DoubleSide,transparent:!0,opacity:0.9,depthTest:!1});const ring=new THREE.Mesh(rg,rm);ring.position.y=0.06;ring.renderOrder=999;e.add(ring);const bg=new THREE.CylinderGeometry(0.08,0.16,18,10,1,!0);const bm=new THREE.MeshBasicMaterial({color:62975,transparent:!0,opacity:0.22,side:THREE.DoubleSide,depthWrite:!1});const beam=new THREE.Mesh(bg,bm);beam.position.y=9.5;beam.renderOrder=998;e.add(beam);const bx=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.86,2.02,0.86)),new THREE.LineBasicMaterial({color:16769126,depthTest:!1,transparent:!0,opacity:0.92}));bx.position.y=1.01;bx.renderOrder=999;e.add(bx);const cv=document.createElement("canvas");cv.width=256;cv.height=64;const ct=cv.getContext("2d");ct.fillStyle="rgba(6,18,28,0.82)";ct.fillRect(18,8,220,48);ct.strokeStyle="#00f5ff";ct.lineWidth=4;ct.strokeRect(18,8,220,48);ct.font="bold 34px sans-serif";ct.fillStyle="#7ffbff";ct.textAlign="center";ct.textBaseline="middle";ct.fillText("MAAX",128,33);const tx=new THREE.CanvasTexture(cv);const sp=new THREE.Sprite(new THREE.SpriteMaterial({map:tx,depthTest:!1,transparent:!0}));sp.scale.set(2.2,0.55,1);sp.position.y=2.65;sp.renderOrder=1000;e.add(sp);u.scene.add(e)}new n.Tween(e.position).to({x:t.x,y:t.y,z:t.z},80).start();const q=(r-e.rotation.y)%(2*Math.PI),w=2*q%(2*Math.PI)-q;new n.Tween(e.rotation).to({y:e.rotation.y+w},80).start()}`

let patchedPvIndexJs = null
function servePatchedPvIndex (res, reqPath) {
  if (patchedPvIndexJs) {
    res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8', 'cache-control': 'no-store' })
    res.end(patchedPvIndexJs)
    return
  }
  const upstream = http.get({ hostname: TAP_HOST, port: TAP_PORT, path: reqPath, timeout: 5000 }, upRes => {
    let chunks = []
    upRes.on('data', c => chunks.push(c))
    upRes.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8')
      if (upRes.statusCode === 200 && raw.includes(TARGET_SNIPPET)) {
        patchedPvIndexJs = raw.replace(TARGET_SNIPPET, REPLACEMENT_SNIPPET)
        console.log('[gateway] patched prismarine-viewer index.js (follow + highlight)')
        res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8', 'cache-control': 'no-store' })
        res.end(patchedPvIndexJs)
      } else {
        res.writeHead(upRes.statusCode || 502, upRes.headers)
        res.end(raw)
      }
    })
  })
  upstream.on('error', err => {
    if (!res.headersSent) res.writeHead(503, { 'content-type': 'text/plain' })
    res.end(err.message)
  })
}

async function tickHub () {
  if (!sseClients.size) return
  if (!evInFlight) {
    evInFlight = true
    fetchJsonLocal(DASH_PORT, `/ev?since=${evSeq}`, 18000)
      .then(d => {
        const list = Array.isArray(d && d.ev) ? d.ev : []
        if (typeof d.next === 'number' && d.next < evSeq) {
          // Dash restarted (m2x-pilot restarted): reset cursor & replay fresh buffer
          evSeq = 0
          evRing = []
          broadcast('reset', '{}')
          return
        }
        if (list.length) {
          for (const item of list) evRing.push(item)
          if (evRing.length > 220) evRing = evRing.slice(-220)
          const startSeq = evSeq
          if (typeof d.next === 'number' && d.next > evSeq) evSeq = d.next
          broadcast('ev', JSON.stringify({ ev: list, start: startSeq, next: evSeq }))
        } else if (typeof d.next === 'number' && d.next > evSeq) {
          evSeq = d.next
        }
      })
      .catch(() => {})
      .finally(() => { evInFlight = false })
  }

  if (!worldInFlight) {
    const now = Date.now()
    const wantVox = !lastVoxelsJson || (now - lastVoxFetchAt >= 4000)
    worldInFlight = true
    fetchJsonLocal(TAP_PORT, wantVox ? '/world?voxels=1' : '/world', 1500)
      .then(d => {
        if (!d) return
        if (wantVox && Array.isArray(d.voxels)) {
          lastVoxFetchAt = now
          const vj = JSON.stringify(d.voxels)
          if (vj !== lastVoxelsJson) {
            lastVoxelsJson = vj
            broadcast('voxels', vj)
          }
          delete d.voxels
        }
        const keyObj = { ...d }
        delete keyObj.t
        const keyJson = JSON.stringify(keyObj)
        if (keyJson !== lastWorldJson) {
          lastWorldJson = keyJson
          lastWorldObj = d
          broadcast('world', JSON.stringify(d))
        }
      })
      .catch(() => {})
      .finally(() => { worldInFlight = false })
  }
}

function ensureHub () {
  if (!hubTimer) {
    hubTimer = setInterval(tickHub, 250)
    pingTimer = setInterval(() => {
      for (const res of sseClients) {
        try { res.write(': ping\n\n') } catch { sseClients.delete(res) }
      }
    }, 15000)
    tickHub()
  }
}

function stopHubIfIdle () {
  if (sseClients.size > 0) return
  if (hubTimer) { clearInterval(hubTimer); hubTimer = null }
  if (pingTimer) { clearInterval(pingTimer); pingTimer = null }
}

function handleSse (req, res) {
  res.writeHead(200, {
    'content-type': 'text/event-stream; charset=utf-8',
    'cache-control': 'no-cache, no-transform',
    'connection': 'keep-alive',
    'x-accel-buffering': 'no',
  })
  res.write(': ok\n\n')
  if (lastWorldObj) res.write(`event: world\ndata: ${JSON.stringify(lastWorldObj)}\n\n`)
  if (lastVoxelsJson) res.write(`event: voxels\ndata: ${lastVoxelsJson}\n\n`)
  if (evRing.length) res.write(`event: ev\ndata: ${JSON.stringify({ ev: evRing, start: Math.max(0, evSeq - evRing.length), next: evSeq })}\n\n`)
  sseClients.add(res)
  ensureHub()
  req.on('close', () => {
    sseClients.delete(res)
    stopHubIfIdle()
  })
}

function proxyHttp (req, res, port, targetPath) {
  const headers = { ...req.headers, host: `127.0.0.1:${port}` }
  const upstream = http.request({
    hostname: TAP_HOST,
    port,
    path: targetPath || req.url,
    method: req.method,
    headers,
  }, upRes => {
    res.writeHead(upRes.statusCode || 502, upRes.headers)
    upRes.pipe(res)
  })
  upstream.on('error', err => {
    if (!res.headersSent) res.writeHead(503, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: false, ready: false, error: err.message }))
  })
  req.pipe(upstream)
}

function createServer (isPublic) {
  const server = http.createServer((req, res) => {
    const u = req.url || '/'
    if (isPublic) res.setHeader('x-robots-tag', 'noindex, nofollow')

    if ((u === '/' || u.startsWith('/?')) && (req.method === 'GET' || req.method === 'HEAD')) {
      try {
        const html = fs.readFileSync(HTML_PATH)
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' })
        res.end(req.method === 'HEAD' ? undefined : html)
      } catch (e) {
        res.writeHead(500); res.end(String(e))
      }
      return
    }
    if (u.startsWith('/stream') && req.method === 'GET') {
      return handleSse(req, res)
    }
    if ((u === '/mc/index.js' || u === '/mc-fp/index.js') && req.method === 'GET') {
      return servePatchedPvIndex(res, u)
    }
    if (u.startsWith('/mc') || u.startsWith('/world')) {
      return proxyHttp(req, res, TAP_PORT, u)
    }
    if (u.startsWith('/ev')) {
      return proxyHttp(req, res, DASH_PORT, u)
    }
    if ((u.startsWith('/chat') || u.startsWith('/cmd')) && req.method === 'POST') {
      if (isPublic) {
        const k = String(req.headers['x-chat-key'] || '').trim()
        if (!chatKey || k !== chatKey) {
          res.writeHead(403, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ ok: false, error: 'lien public en lecture seule (utilise le tunnel local 127.0.0.1:8766)' }))
          return
        }
      }
      return proxyHttp(req, res, TAP_PORT, u.startsWith('/cmd') ? '/cmd' : '/say')
    }
    res.writeHead(404, { 'content-type': 'text/plain' })
    res.end('not found')
  })

  // Transparent WebSocket upgrade tunnel for prismarine-viewer Socket.IO (/mc/socket.io, /mc-fp/socket.io)
  server.on('upgrade', (req, clientSocket, head) => {
    const u = req.url || ''
    if (!u.startsWith('/mc')) {
      clientSocket.destroy()
      return
    }
    const up = net.connect(TAP_PORT, TAP_HOST, () => {
      let raw = `${req.method} ${u} HTTP/${req.httpVersion}\r\n`
      for (let i = 0; i < req.rawHeaders.length; i += 2) {
        const k = req.rawHeaders[i]
        const v = req.rawHeaders[i + 1]
        raw += `${k}: ${k.toLowerCase() === 'host' ? `127.0.0.1:${TAP_PORT}` : v}\r\n`
      }
      raw += '\r\n'
      up.write(raw)
      if (head && head.length) up.write(head)
      up.pipe(clientSocket)
      clientSocket.pipe(up)
    })
    up.on('error', () => clientSocket.destroy())
    clientSocket.on('error', () => up.destroy())
  })

  return server
}

createServer(false).listen(LOCAL_PORT, '127.0.0.1', () => {
  console.log(`[gateway] local viewer ready on http://127.0.0.1:${LOCAL_PORT}/`)
})
createServer(true).listen(PUBLIC_PORT, '127.0.0.1', () => {
  console.log(`[gateway] public read-only viewer ready on http://127.0.0.1:${PUBLIC_PORT}/`)
})
