// Zero-dependency Node.js HTTP + WebSocket reverse proxy for the unified M2X
// live viewer (supports prismarine-viewer Socket.IO WebSockets!).
// Listens on:
//   - 127.0.0.1:8766 (local SSH tunnel: full access incl. POST /chat)
//   - 127.0.0.1:8768 (public Cloudflare Tunnel: read-only, POST /chat -> 403 unless X-Chat-Key)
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
    if (u.startsWith('/mc') || u.startsWith('/world')) {
      return proxyHttp(req, res, TAP_PORT, u)
    }
    if (u.startsWith('/ev')) {
      return proxyHttp(req, res, DASH_PORT, u)
    }
    if (u.startsWith('/chat') && req.method === 'POST') {
      if (isPublic) {
        const k = String(req.headers['x-chat-key'] || '').trim()
        if (!chatKey || k !== chatKey) {
          res.writeHead(403, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ ok: false, error: 'lien public en lecture seule (utilise le tunnel local pour parler à Maax)' }))
          return
        }
      }
      return proxyHttp(req, res, TAP_PORT, '/say')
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
