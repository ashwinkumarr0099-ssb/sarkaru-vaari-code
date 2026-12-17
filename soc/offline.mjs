import {r} from './emotion-is-prop-valid.esm.CkL99N7j.js'
import {t} from './react-dom.BDXZ-XiQ.js'
import build from './dashboard.mjs'
const React=r()
const data=await (await fetch('/arena.json')).json()
t().createRoot(document.getElementById('root')).render(React.createElement(build(React,data)))
