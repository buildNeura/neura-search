# A tour in screenshots

Every picture below is Neura Search running on one laptop (an Apple M2 with 16 GB), taken on
28 November 2026. Nothing is mocked up.

**What the test install had in it**
- 102 passages from ten Wikipedia articles on batteries, as public web content
  ([CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/); each result links to its article).
- 11 documents from **Example Labs, a made-up company**: a lab report, a helpdesk ticket, meeting
  notes, two people's research notes and so on. They are written for this tour.

**The models**: the defaults, from one DeepInfra key and nothing else.
- Embeddings: Qwen3-Embedding-8B, vectors cut to 1024 numbers.
- Reranking: Qwen3-Reranker-8B.
- Chat and reasoning: DeepSeek V4 Pro.
- The three 0.45 score cutoffs were set to 0.55 for this model, as
  [models.md](models.md#score-cutoffs-check-them-for-your-embedding-model) describes.

**Three recordings.** They play at full quality on [search.buildneura.com](https://search.buildneura.com/#how);
the waits on the model are sped up.

Graph search: the question typed, the results read (each says where it came from), highlighted as
their own graph, then one opened with its related findings.

![A recording of graph search.](images/graph-search.webp)

Reasoning: Reason walks the graph step by step to an answer with its sources, then the nodes it
used are highlighted.

![A recording of Reason.](images/reasoning.webp)

The workbench: the 13 results through its overview, embedding map, clusters, topics, word cloud,
relationships and correlations, then an AI interpretation of the map.

![A recording of the analysis workbench.](images/workbench.webp)

**What is not shown**
- Growing the graph from the live web and deep research need the web-discovery and page-reading
  services, which were not running on the laptop.

## Search

**The home screen.** The graph of everything the install knows, and one box to ask it.

![The home screen: the knowledge graph and a search box under "Ask a living brain."](images/home.webp)

**A question and its results as a graph.** "Why do battery cells lose capacity?" finds 13
results: the lab's own report first (0.87), then a colleague's research note (0.83), then the notes
of the team's cell review meeting. "Highlight these results on the graph" lays them out as their own
connected set, ready to analyse, compare, focus, collect or open in the workbench.

![The 13 results highlighted as a graph, with the results panel and the selection actions.](images/search-graph.webp)

**One piece of knowledge.** Who may see it (company), its theme, its influence, when it was
checked, the entities in it, and the related findings, each with its strength.

![The Lab report Q3 node with its labels, full text and related findings.](images/node.webp)

**Themes.** The install groups what it knows into clusters by itself, and the chat model names
them: here ten themes in two groups, such as "Battery capacity loss analysis", "Solid Electrolyte
Interphase" and "Thermal Runaway Phenomena".

![The clusters panel listing themes and how many pieces each holds.](images/clusters.webp)

## Reasoning and chat

**Reason.** Watch it think: it checks the question against the graph step by step, shows which
pieces it used, then writes an answer that refers to them (h1, h2...).

![Reason: the steps it took through the graph and the reasoned answer.](images/reason.webp)

**Chat.** A conversation grounded in the library, with numbered sources under every answer and
suggested follow-ups.

![Chat: an answer about capacity loss with numbered sources and follow-up questions.](images/chat.webp)

**Analyze a selection.** Reasoning over just the pieces you selected.

![Analyze: the selected pieces read one by one, then a reasoned answer.](images/analyze.webp)

**Compare.** Where the selected sources agree and where they conflict.

![Compare: agreements and conflicts between the selected pieces.](images/compare.webp)

## The analysis workbench

Open any selection in the workbench: more than thirty views, from distributions to regression, and every chart exports to PNG and its table to CSV.

![The workbench overview: 13 pieces analysed, 45 links, 2 clusters, and the pipeline of analyses.](images/workbench-overview.webp)

![Embedding map: each piece placed by meaning, coloured by cluster.](images/workbench-map.webp)

![Topics: themes found in the text, with their words.](images/workbench-topics.webp)

![Word cloud: the words that mark this selection.](images/workbench-wordcloud.webp)

![Relationships: how strongly each cluster links to the others.](images/workbench-relationships.webp)

**AI interpretation and insights.** "Interpret" explains the chart in front of you and takes
follow-up questions; "Insights" writes a report across the whole selection: themes, agreements,
conflicts and gaps.

![Interpret: an AI note on the overview, with a box for follow-up questions.](images/workbench-interpret.webp)

![Insights: a report of themes and agreements across the 13 pieces.](images/workbench-insights.webp)

**Your own data.** The same workbench on a CSV you paste or upload; here, Example Labs' made-up
field data of battery capacity by month and climate.

![Regression on the CSV: capacity and fast charges against months, with confidence intervals.](images/data-regression.webp)

![Correlations between the CSV's numeric columns.](images/data-correlations.webp)

![Distributions of every column, and rows over time.](images/data-distributions.webp)

## The company brain

**Skills.** Ask for a procedure in a sentence; the install writes it from the company's own
documents, versioned and cited. Here, how support handles a battery returned for lost capacity.

![Skills: writing a skill, and the ready handle-battery-return skill at version 1.](images/skills.webp)

**Team feed.** Ideas, write-ups and questions; every post becomes searchable company knowledge.

![The team feed with a post proposing a charge-limit setting.](images/feed.webp)

**Data sources.** Accounts the brain reads from on its own, such as Gmail, once the operator
sets them up.

![Data sources: adding Gmail and the list of connected accounts.](images/sources.webp)

**Account and people.** Each person's password, the apps and API keys they allowed, and the
company's people and their roles.

![Account and people: password, connected apps and keys, and adding people.](images/people.webp)

## Running it

**Crawler.** Where the bots start, how far they go, which words a page must mention to be kept,
and how many bots run. Here a seed of two Wikipedia articles waits, because the bots were off.

![The crawler page: bot numbers, starting the bots somewhere, and a waiting seed.](images/crawler.webp)

**Admin.** Settings for the whole install: quality and visitors, how the index grows, the AI
models for each job, and limits.

![The admin console: coverage and quality, searches that found nothing, and the settings index.](images/admin.webp)
