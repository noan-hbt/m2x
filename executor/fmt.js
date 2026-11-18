// AST -> DSL text for values and conditions (port of the parts of dsl/fmt.py the executor needs: `<ev> surprise COND`).
const fmtDur = s => s % 3600 === 0 ? `${s / 3600}h` : s % 60 === 0 ? `${s / 60}m` : `${s}s`
const fmtNum = x => String(x)   // JS loses the int/float distinction; parse.js keeps floats with a '.' only when not integral
const fmtPos = p => '(' + p.pos.join(',') + ')'

function fmtValue (v) {
  if (typeof v === 'number') return fmtNum(v)
  if ('name' in v && Object.keys(v).length === 1) return v.name
  if ('tag' in v) return 'tag:' + v.tag
  if ('ref' in v && 'i' in v) return `$${v.ref}${v.i}`
  if ('place' in v) return '@' + v.place
  if ('entity' in v) return '#' + v.entity + (v.ref ? '.' + v.ref : '')
  if ('dur' in v) return fmtDur(v.dur)
  if ('text' in v) return '"' + v.text.replace(/\\/g, '\\\\').replace(/"/g, '\\"') + '"'
  if ('pos' in v) return fmtPos(v)
  if ('box' in v) return '(' + fmtPos(v.box[0]) + ',' + fmtPos(v.box[1]) + ')'
  if ('list' in v) return '[' + v.list.map(fmtValue).join(', ') + ']'
  throw new Error('unknown value ' + JSON.stringify(v))
}

function fmtCond (c, parent) {
  if (c.or) { const s = c.or.map(x => fmtCond(x, 'or')).join(' | '); return parent === 'and' || parent === 'not' ? `(${s})` : s }
  if (c.and) { const s = c.and.map(x => fmtCond(x, 'and')).join(' & '); return parent === 'not' ? `(${s})` : s }
  if (c.not) return '!' + fmtCond(c.not, 'not')
  if (c.flag) return c.flag
  let m = c.metric
  if (c.arg) m += '(' + fmtValue(c.arg) + ')'
  const num = c.rel ? (c.value >= 0 ? '+' + fmtNum(c.value) : '~' + fmtNum(c.value)) : fmtNum(c.value)
  return `${m}${c.cmp}${num}`
}

module.exports = { fmtCond, fmtValue, fmtDur }
