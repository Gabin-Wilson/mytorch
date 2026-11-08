import { setupAnalyze } from "./analyze.js";
import { setupJourney } from "./journey.js";
import { setupMistakes } from "./mistakes.js";
import { loadNetwork } from "./network.js";

const CONFIG_FILE = "config.json";

// "no-cache" revalidates with the server, so a retrained network is never read from a stale cache.
async function fetchOk(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`${url}: HTTP ${response.status}`);
  }
  return response;
}

function loadScript(url) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = url;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`could not load ${url}`));
    document.head.append(script);
  });
}

function loadStyle(url) {
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = url;
  document.head.prepend(link);
}

function setupTabs(onShow) {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const show = (selected) => {
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !active;
    }
    onShow(selected.getAttribute("aria-controls"));
  };
  tabs.forEach((tab) => tab.addEventListener("click", () => show(tab)));
  return (panel) => show(tabs.find((tab) => tab.getAttribute("aria-controls") === panel));
}

function showBanner(message) {
  const banner = document.getElementById("banner");
  banner.textContent = `${message}.`;
  banner.hidden = false;
}

function fail(error) {
  showBanner(`${error.message}. Serve the page with "make -C bonus serve" and open it from there`);
}

async function start() {
  const config = await (await fetchOk(CONFIG_FILE)).json();
  loadStyle(config.libraries.chessboardStyle);
  await loadScript(config.libraries.jquery);
  await loadScript(config.libraries.chessboardScript);
  const [{ Chess }, buffer, mistakes, progression] = await Promise.all([
    import(config.libraries.chess),
    fetchOk(config.network).then((response) => response.arrayBuffer()),
    fetchOk(config.data.mistakes).then((response) => response.json()),
    fetchOk(config.data.progression).then((response) => response.json()),
  ]);
  const network = loadNetwork(buffer);
  if (JSON.stringify(network.header.trained) !== JSON.stringify(mistakes.trained)) {
    showBanner("The Mistakes tab and the figures describe another network: run \"make -C bonus figures\"");
  }
  document.getElementById("weight-count").textContent =
    `${network.parameters.toLocaleString("en-US")} weights`;
  const pieceTheme = (piece) => config.pieces.replace("{piece}", piece);
  const analyze = setupAnalyze({ config, network, Chess, pieceTheme });
  const journey = setupJourney(progression);
  let showTab = () => {};
  const gallery = setupMistakes({ config, data: mistakes, pieceTheme, open: (fen) => {
    showTab("analyze");
    analyze.load(fen);
  } });
  showTab = setupTabs((panel) => {
    if (panel === "analyze") analyze.resize();
    if (panel === "mistakes") gallery.show();
    if (panel === "journey") journey.show();
  });
}

start().catch(fail);
