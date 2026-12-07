# Registro delle modifiche

Le voci più recenti stanno in cima.

## Non ancora rilasciato

### Aggiunto
- **Pixel art**: livello `pixel`, una griglia di celle salvata come righe di caratteri piu' una
  tavolozza. Strumenti `add_pixel_layer` (anche da `rows`/`palette`, o `source=<livello>` per
  pixelare una foto in pochi colori), `pixel_draw` (incolla ASCII art, `over` per gli sprite),
  `pixel_paint` (celle, linee, rettangoli, ellissi, secchiello, sostituzione), `pixel_read`
  (la griglia come testo) e `set_pixels` (celle, grandezza, tavolozza che ricolora tutto).
  `preview(layer=<pixel>, grid=true)` numera le celle. Nell'editor: pulsante nel pannello livelli,
  pennello e gomma che dipingono celle intere con la griglia sopra, tavolozza nelle proprieta'.
- **Memoria fra i documenti** in `~/.pedit/MEMORIA.md`: `remember`, `forget`, `memory` da MCP e
  dalla chat; `project_create`/`project_open` la restituiscono, l'assistente la riceve nel
  contesto, la UI la mostra e la fa modificare (icona nella scheda Assistant).
- **Cronologia delle chat**: ogni conversazione si salva in `~/.pedit/chat/` a ogni turno, anche
  per una foto aperta e mai salvata come documento. Riaprendo il documento (o la stessa foto) torna
  l'ultima conversazione (sessione di Claude Code, cronologia dei modelli via API, oppure la
  conversazione come testo se il modello e' cambiato); "New conversation" archivia quella di prima
  invece di cancellarla, e l'icona dell'orologio nella chat le elenca, le cerca, le riapre e le
  elimina. Cambiare scheda non interrompe piu' la chat. Le chat in `<documento>.chat.json` delle
  versioni di prima entrano nell'archivio da sole.
- **File nella chat**: `@` apre l'elenco dei file della cartella del documento (frecce, Invio,
  sottocartelle) e li allega come riferimento; `+ file`, trascinare o incollare fanno lo stesso.
- **Finestra di file del sistema** per Open, Import, Save e i percorsi di New/Export (`finestre.py`,
  tkinter in un processo a parte, percorsi veri). Dove manca, Import usa il selettore del browser.
- **`ask_user`**: domande con opzioni da cliccare nell'editor, al posto delle scelte prese a caso.
  Anche la conferma dell'export passa da qui.
- **Skill, server MCP, plugin e browser dell'utente nell'assistente**: tre livelli d'accesso nelle
  impostazioni (solo editor / editor + skill e server MCP / accesso completo). Con Claude Code la
  sua configurazione, `--chrome`, modalita' `auto`; con i modelli via API pedit fa da client verso
  i server MCP di Claude Code, Claude Desktop e `~/.pedit/mcp.json`, piu' le skill come `use_skill`.
- **Modello e sforzo in un clic** dalla pastiglia in cima alla chat (`--effort` per Claude Code,
  `output_config.effort` per Claude via API). Fra i modelli c'e' anche `fable`.
- **Versioni del documento**: `snapshot`, `snapshots`, `restore_snapshot`, `delete_snapshot`,
  `compare_versions` (livelli cambiati e percentuale di pixel, o le due versioni affiancate) e la
  scheda *Versions* nella UI.
- **Look personali**: `create_look` (dai filtri di un livello o da una lista), `delete_look`;
  compaiono in `list_looks`, nella scheda *Looks* e si applicano con `apply_look` in ogni documento.
- `system_info`: versione, extra installati, ComfyUI, dove stanno memoria e impostazioni.
- **Modelli per compito e qualita' delle immagini** nella finestra *AI models*: ogni compito ha un
  elenco a tendina con i soli modelli che lo sanno fare (piu' "Other…" per scrivere un id a mano) e
  due parole su quando sceglierli. Per i servizi tipo OpenAI c'e' la qualita' (`auto`, `low`,
  `medium`, `high`, `xhigh`, `max`), anche da `ai_services(quality=...)`: vale per generare,
  modificare e riempire. Il predefinito di OpenAI e' `gpt-image-2.6-sunburst`.
- **Modello e qualita' per singola chiamata**: `generate_image`, `edit_image`, `inpaint` ed
  `expand_canvas` accettano `model` e `quality`, che valgono per quella chiamata al posto delle
  impostazioni di *AI models*. Nell'editor le finestre Generate, Edit, Generative fill ed Expand
  mostrano le due scelte quando il motore e' un servizio in rete. Un'opzione chiesta a chi non la
  capisce (IA locale, servizio senza qualita') e' un errore chiaro, non viene ignorata.
- **Complessita' per GPT Image 2.6** (`complexity`: `low`, `medium`, `high`): quanto il modello
  ragiona sulla scena prima di disegnarla. E' un'impostazione di *AI models* (anche
  `ai_services(complexity=...)`) e un'opzione per chiamata degli stessi quattro strumenti. Parte solo
  verso i modelli 2.6; chiesta per un altro modello e' un errore.
- **Immagini di riferimento in `edit_image`**: `references=[livelli]` (fino a 15) manda altri
  livelli insieme all'immagine da modificare: un oggetto da mettere nella scena, uno stile da
  copiare. Vale anche per i livelli nascosti. Con GPT Image 2.6, Gemini e OpenRouter; gli altri servizi
  lo dicono con un errore. Nell'editor: *Reference layers* nella finestra Edit.
- **Sfondo trasparente** con GPT Image 2.6: `generate_image(background="transparent")` crea un
  livello gia' scontornato (loghi, adesivi, oggetti da posare sopra altri livelli) e
  `edit_image(background="transparent")` restituisce il risultato senza fondo. Nell'editor: la casella
  *Transparent background* nelle finestre Generate ed Edit.
- **Piu' varianti in una chiamata** con GPT Image 2.6: `generate_image(n=...)` ed `edit_image(n=...)`,
  fino a 4. Arrivano in un gruppo, un livello per variante, la prima visibile e le altre nascoste:
  si confrontano accendendole una alla volta. Un solo undo le toglie tutte. Nell'editor: il campo
  *Variants* nelle finestre Generate ed Edit.
- **Modifiche guidate da segni** con GPT Image 2.6: `edit_image(markup_layer=<livello>)`. Si
  disegnano dei segni sopra l'immagine (una freccia, un cerchio, due parole) su un livello a parte
  e il modello li usa per capire dove e cosa cambiare: riceve l'immagine senza quel livello e i
  segni come PNG trasparente della stessa misura. Vale per una zona o per tutta l'immagine; dopo,
  il livello dei segni viene nascosto. Nell'editor: *Markup layer* nella finestra Edit.

### Cambiato
- Le istruzioni per gli agenti (`mcp_server.ISTRUZIONI`) dicono quando usare le opzioni per
  chiamata e che il costo sale con qualita', complessita' e misura. README e AGENTS.md aggiornati.
- **Risoluzione piena con GPT Image 2.6**: modifica, riempimento ed espansione mandavano a OpenAI
  l'immagine ridotta a 1024 px e ricevevano una delle tre misure fisse, poi stirata sulla sorgente.
  Ora la richiesta ha il rapporto della sorgente (fra 1:3 e 3:1), lati multipli di 16 e fino a
  2560x1440 pixel in tutto; `generate_image` chiede la misura del documento. Ogni altro
  modello, servizi compatibili OpenAI compresi, resta sulle tre misure fisse.
- **Via DALL·E**: OpenAI ha spento `dall-e-2` e `dall-e-3`. Non sono piu' fra i modelli suggeriti e
  le richieste non mandano piu' `response_format` (GPT Image risponde sempre in base64). Un servizio
  compatibile che risponde con un indirizzo si legge come prima.
- L'assistente via API si fermava dopo 16 giri: un fotomontaggio ne vuole di piu' (ora 80).
- Le modifiche dell'assistente in chat passano sotto lo stesso lucchetto della UI; domande,
  anteprime e ricerche restano fuori.
