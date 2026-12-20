const form = document.getElementById("chat-form");
const input = document.getElementById("prompt");
const send = document.getElementById("send");
const messages = document.getElementById("messages");
const statusEl = document.getElementById("status");
const statusText = statusEl.querySelector("span");
const history = [];
const MAX_HISTORY_MESSAGES = 8;
const MAX_HISTORY_ITEM_CHARS = 1500;

function addMessage(role, text) {
  const article = document.createElement("article");
  article.className = "message " + (role === "user" ? "user" : "assistant");
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "Y" : "E";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const speaker = document.createElement("span");
  speaker.className = "speaker";
  speaker.textContent = role === "user" ? "YOU" : "ETHE";
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  bubble.append(speaker, paragraph);
  article.append(avatar, bubble);
  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
}

async function checkStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    statusEl.classList.toggle("ready", Boolean(data.ready));
    statusText.textContent = data.ready ? " Model ready" : " Model not ready";
    statusEl.title = data.message || "";
  } catch {
    statusText.textContent = " Offline";
  }
}

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 130) + "px";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || send.disabled) return;

  addMessage("user", message);
  input.value = "";
  input.style.height = "auto";
  send.disabled = true;
  addMessage("assistant", "ETHE sedang memproses...");
  const pendingNode = messages.lastElementChild;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history: history.slice(-MAX_HISTORY_MESSAGES) }),
    });
    const data = await response.json();
    pendingNode.remove();
    if (!response.ok) throw new Error(data.error || "Permintaan gagal.");
    addMessage("assistant", data.reply);
    history.push(
      { role: "user", content: message.slice(-MAX_HISTORY_ITEM_CHARS) },
      { role: "assistant", content: String(data.reply).slice(-MAX_HISTORY_ITEM_CHARS) },
    );
    if (history.length > MAX_HISTORY_MESSAGES) {
      history.splice(0, history.length - MAX_HISTORY_MESSAGES);
    }
  } catch (error) {
    pendingNode.remove();
    addMessage("assistant", "Error: " + error.message);
  } finally {
    send.disabled = false;
    input.focus();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

checkStatus();
