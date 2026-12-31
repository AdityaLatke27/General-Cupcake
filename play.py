"""Play against your bot in the browser.   python play.py
Needs only python-chess and the compiled engine in this folder. Nothing goes online."""
import json, os, subprocess, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import chess, chess.engine

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "chessbot.exe" if os.name == "nt" else "chessbot"
PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, NAME)

PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Play Chessbot</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;background:#1e1f24;color:#e8e8ea;font:15px system-ui,sans-serif;display:flex;
  flex-wrap:wrap;gap:24px;justify-content:center;padding:24px}
#board{--s:min(11vw,72px);display:grid;grid-template-columns:repeat(8,var(--s));grid-auto-rows:var(--s);
  border-radius:8px;overflow:hidden;box-shadow:0 8px 30px #0008}
.sq{display:flex;align-items:center;justify-content:center;font-size:calc(var(--s)*.78);cursor:pointer;
  position:relative;user-select:none;font-family:"Segoe UI Symbol","DejaVu Sans",serif}
.l{background:#eedab5}.d{background:#b08462}.last{box-shadow:inset 0 0 0 100px #ffe0004d}
.sel{box-shadow:inset 0 0 0 100px #2e9e5b80}
.dot::after{content:"";position:absolute;width:28%;height:28%;border-radius:50%;background:#1d6b3c99}
.w{color:#fff;text-shadow:0 0 2px #000,0 0 2px #000,0 1px 3px #000}.b{color:#15151a}
#side{width:260px;display:flex;flex-direction:column;gap:12px}
select,button{font:inherit;padding:8px;border-radius:6px;border:1px solid #555;background:#2c2e35;color:inherit}
button{cursor:pointer}label{display:flex;justify-content:space-between;align-items:center}
#status{font-size:18px;font-weight:600}#moves{background:#26272d;border-radius:6px;padding:10px;
  height:220px;overflow:auto;line-height:1.7}small{color:#9a9ba3}
</style></head><body>
<div id="board"></div>
<div id="side">
  <div id="status">Loading...</div><small id="info"></small>
  <label>You play <select id="color"><option value="white">White</option><option value="black">Black</option></select></label>
  <label>Bot thinks <select id="secs"><option value="0.05">0.05 s</option><option value="0.3">0.3 s</option>
    <option value="1">1 s</option><option value="3" selected>3 s</option><option value="10">10 s</option></select></label>
  <label>Promote to <select id="promo"><option value="q">Queen</option><option value="r">Rook</option>
    <option value="b">Bishop</option><option value="n">Knight</option></select></label>
  <button id="new">New game</button><button id="undo">Take back</button>
  <div id="moves"></div>
</div>
<script>
const G={p:"\u265F",n:"\u265E",b:"\u265D",r:"\u265C",q:"\u265B",k:"\u265A"};
let st=null, sel=null, busy=false;
const $=id=>document.getElementById(id);
async function send(path,body){
  const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body||{})});
  return r.json();
}
function draw(){
  const rows=st.fen.split(" ")[0].split("/"), at={};
  rows.forEach((row,i)=>{let f=0;for(const c of row){if(/\d/.test(c)) f+=+c; else at["abcdefgh"[f++]+(8-i)]=c}});
  const flip=st.human==="black", board=$("board"); board.innerHTML="";
  for(let i=0;i<64;i++){
    const f=flip?7-i%8:i%8, r=flip?Math.floor(i/8):7-Math.floor(i/8), name="abcdefgh"[f]+(r+1);
    const d=document.createElement("div"), p=at[name];
    d.className="sq "+((f+r)%2?"l":"d");
    if(st.last && (st.last.slice(0,2)===name||st.last.slice(2,4)===name)) d.classList.add("last");
    if(sel===name) d.classList.add("sel");
    if(sel && st.legal.some(m=>m.startsWith(sel+name))) d.classList.add("dot");
    if(p){const s=document.createElement("span");s.textContent=G[p.toLowerCase()]+"\uFE0E";
      s.className=p===p.toUpperCase()?"w":"b";d.appendChild(s)}
    d.onclick=()=>click(name); board.appendChild(d);
  }
  $("status").textContent=busy?"Bot is thinking...":st.status;
  $("info").textContent=st.info;
  $("moves").textContent=st.sans.map((s,i)=>(i%2?"":(i/2+1)+". ")+s).join(" ");
  $("moves").scrollTop=1e6;
}
async function botTurn(){
  if(!st.botToMove) return;
  busy=true; draw(); st=await send("/bot"); busy=false; draw();
}
async function click(name){
  if(busy||st.botToMove) return;
  if(sel){
    const found=st.legal.filter(m=>m.startsWith(sel+name));
    if(found.length){
      const move=found.length>1?sel+name+$("promo").value:found[0];
      sel=null; st=await send("/move",{move}); draw(); return botTurn();
    }
  }
  sel=st.legal.some(m=>m.startsWith(name))?name:null; draw();
}
async function start(){
  if(busy) return; sel=null;
  st=await send("/new",{color:$("color").value,seconds:+$("secs").value}); draw(); botTurn();
}
$("new").onclick=start;
$("secs").onchange=async()=>{ if(!busy){st=await send("/time",{seconds:+$("secs").value});draw()} };
$("undo").onclick=async()=>{ if(!busy){sel=null;st=await send("/undo");draw();botTurn()} };
start();
</script></body></html>"""

def evaluation():
    """Which evaluation the engine loaded: 'network' or 'hand-written'."""
    out = subprocess.run([PATH], input="uci\nquit\n", capture_output=True, text=True, timeout=30).stdout
    return "network" if "evaluation: network" in out else "hand-written"

def game_over(board):
    """The outcome, but a repetition or 50-move draw only once it has actually happened.
    (claim_draw=True also ends the game when the next move merely could repeat.)"""
    if board.outcome():
        return board.outcome()
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.halfmove_clock >= 100:
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


class Game:
    warning = ""

    def __init__(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(PATH)
        # search on every physical core (logical processors / 2), not just one
        threads = max(1, (os.cpu_count() or 2) // 2)
        if "Threads" in self.engine.options:
            self.engine.configure({"Threads": threads})
            print(f"Engine threads: {threads}")
        self.lock = threading.Lock()
        self.new("white", 3.0)

    def new(self, color, seconds):
        self.board, self.sans, self.info = chess.Board(), [], ""
        self.human, self.seconds, self.id = color, seconds, object()

    def push(self, move):
        self.sans.append(self.board.san(move))
        self.board.push(move)

    def bot_to_move(self):
        return (not game_over(self.board)
                and self.board.turn != (self.human == "white"))

    def bot(self):
        if self.bot_to_move():
            r = self.engine.play(self.board, chess.engine.Limit(time=self.seconds),
                                 game=self.id, info=chess.engine.INFO_ALL)
            score = r.info.get("score")
            if score:
                v = score.white()
                text = f"mate in {abs(v.mate())}" if v.is_mate() else f"{v.score() / 100:+.2f}"
                self.info = f"Bot's view: {text} (plus favours White), depth {r.info.get('depth')}"
            self.push(r.move)

    def undo(self):
        """Back to your previous turn."""
        while self.board.move_stack:
            self.board.pop()
            self.sans.pop()
            if self.board.turn == (self.human == "white"):
                break

    def state(self):
        b = self.board
        outcome = game_over(b)
        if outcome:
            why = outcome.termination.name.replace("_", " ").lower()
            status = f"Game over {outcome.result()} ({why})"
        else:
            status = ("Check! " if b.is_check() else "") + ("Your move" if not self.bot_to_move() else "Bot's move")
        return {"fen": b.fen(), "human": self.human, "status": self.warning + status, "info": self.info,
                "sans": self.sans, "last": b.peek().uci() if b.move_stack else None,
                "legal": [] if outcome else [m.uci() for m in b.legal_moves],
                "botToMove": self.bot_to_move()}

game = None

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        # JSON only, so that other web pages cannot drive the engine
        if self.headers.get("Content-Type") != "application/json":
            return self.reply(400, b"{}", "application/json")
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with game.lock:
            if self.path == "/new":
                game.new(data["color"], float(data["seconds"]))
            elif self.path == "/time":
                game.seconds = float(data["seconds"])
            elif self.path == "/move":
                move = chess.Move.from_uci(data["move"])
                if move in game.board.legal_moves and not game.bot_to_move():
                    game.push(move)
            elif self.path == "/bot":
                game.bot()
            elif self.path == "/undo":
                game.undo()
            body = json.dumps(game.state()).encode()
        self.reply(200, body, "application/json")

if __name__ == "__main__":
    if not os.path.exists(PATH):
        sys.exit(f"Engine not found: {PATH}\nCompile it first (see README.md).")
    game = Game()
    kind = evaluation()
    print(f"Engine evaluation: {kind}")
    if kind != "network":
        print("WARNING: the network did not load, so the bot is much weaker. "
              "Recompile it, and keep chessbot.nnue in the same folder.")
        game.warning = "WARNING: network not loaded (weak mode). "
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000   (Ctrl+C to quit)")
    webbrowser.open("http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        game.engine.quit()
