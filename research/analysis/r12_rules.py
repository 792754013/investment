"""第 0 步的编码规则和 H(t) 打分表（docs/research/NEWS-step0-coding.md）。

2026-12-08 在看任何价格之前写定，sha256 记入 trials（variant=h_table_frozen）。
定稿后不改；要改必须另记一次试验并在结论里写明。
修订 1（2026-12-08，仍未看事件后的价格，variant=h_table_amend1）：加基础性威胁类 foundation；
系统性实体和政府行动方的名称改为不区分大小写（原来 "Bitcoin""Court" 等首字母大写的写法匹配不上）。H(t) 打分表不变。
修订 2（同日，仍未看事件后价格，variant=h_table_amend2）：系统性事件按具体机构 / 链 / 辖区分线（原来全部系统性消息
按大类共用一条线，一条线能连续半年）；只顺带提到 Bitcoin 的犯罪新闻不再算系统性；排除 Bitcoin Cash、Ethereum Classic 等分叉币；
"recover" 只在"追回资金"的意思下算补救（原来价格"回升"也被算进去）；中国式"打击、禁令"标题没有行动方的词也算辖区行动。
修订 3（2026-12-09，variant=h_table_amend3）：加 withdrawal 类（提币受阻、挤兑、流动性 / 偿付压力），大类归 solvency、
算系统性，顺序放最后（"被盗后限制提币"仍算被盗）。起因：FTX 2022-11-08 的"限制提币""停止处理提币"标题被漏判，
是在看过案例价格之后发现的，所以这次修订不是盲改；全量抽 40 条后又改两处（variant=h_table_amend3b）：block 只认
blocks/blocked/blocking（原来误中 BlockFi）；只有提币、挤兑类标题才让系统性机构优先于单币。规则按全量标题抽样定，不按案例结果调，"bank run 以外的 run on"
因抽样多为"bull run on"误中而不用。"停止 / 限制 … 提币"这种结构算"已发生"（实质 2），其余提币类为 1，带传闻、担忧词的为 0。
修订 4（2026-12-09，variant=h_table_amend4）：起因是加入 Decrypt 后 14 个案例里两处误判（看过价格之后发现，不是盲改）；
规则按全量标题抽样定。① 基础性威胁里的评论、问句、辟谣、防御准备和行情、NFT 杂音不算事件（family 返回 None），
只留新进展（新的攻击、漏洞、研究突破）；用户列的标准案例里有"量子计算威胁的几轮报道"，所以不整类排除。
② 回顾、复盘类报道（往年年份、周年、"根源"、"已倒闭的 X"、"X 的债务人 / 债权人"等）不另起事件线：
同标的同大类有存续线就照常加入，没有就挂到上一条同类线上（只计数，不更新状态、不出 update），再没有就丢弃。
修订 5（2026-12-09，variant=h_table_amend5）：加官方公告来源。SEC、CFTC、司法部新闻稿的来源等级一律为 4（政府 / 监管 / 法院）；
Bitcoin Core 的安全公告（CVE、漏洞披露）为 3（当事方官方），算 BTC 的基础性威胁、实质 1。是否算系统性仍按标题内容判断，
不因为来源是政府就算（司法部大量个案诈骗公告会淹没"美国监管"线）。
修订 5 补（2026-12-09，variant=h_table_amend5c）：代币名称是普通英文单词的不认（near、across、strike、momentum 等，
见 NAME_STOP），代码 ATM、CYBER 进易混表。起因是司法部公告里 "Bitcoin ATM""Scam Center Strike Force" 被认成代币，
回查发现媒体标题里早就有同样的误认（"Across Major Exchanges""Struggle Near $19.5K"）。
同一修订：结案信号里的 dismiss 只认"驳回诉讼 / 指控 / 案件"，"驳斥传闻"改算否认。起因是"萨尔瓦多总统驳斥该国在 FTX 存有比特币的传闻"
被当成结案，把 FTX 偿付危机线在 11-10 关掉了。
规则方案 v2（2026-12-09，用户确认 NEWS-plan.md 第 14 节，variant=rules_v2_facts）：
① 每条消息加"事实类型"fact（调查、执法起诉、逮捕起诉个人、定罪、暂停提币、资不抵债、脱锚、被盗、底层漏洞等）；
"升级"改为：事实类型在线内第一次出现（不含首条）。原来按线内实质 / 来源等级创新高，会封顶（FTX 10 月的调查已到顶，11 月崩盘不算升级）。
② 只有实质消息（实质程度 ≥ 1，或反向信号）才重置事件线的"无进展"计时；评论、传闻照样归进线里，但不把线拖长。
③ "高确定事实"high_conf（问句、传闻、警告类措辞一律不算）（直接执行用）：实质 2 的暂停提币、资不抵债、脱锚，以及系统性机构的创始人 / CEO 被捕或被起诉。
被盗是否高确定要看金额占成交额（门槛在执行层，{10%, 50%}），这里只记金额。
同日核对案例（只看新闻）后补：实质 2 加 depegs / de-pegged；"paused’ withdrawals"中间的引号；标题同时点名两家以上系统性机构时不算高确定
（"Binance CEO says he didn’t master plan FTX’s collapse"被当成 Binance 资不抵债）；
全量抽查 15 条高确定事实，大半是事后提到旧事的报道，改为动作必须是机构作主语的动词句（HC_VERB）；
创始人一类要求是执法方的动作（被捕、被起诉、被控），排除驳回、申请、考虑、助手、反向信号（PERSON_ACT、PERSON_NOT）；周报、合集类栏目标题不算（ROUNDUP）。
这些是在 14 个案例价格已经看过之后写的（案例只作检查，不作证据），写时没有看任何回测收益。
只依赖标题文本和来源，不依赖价格或结局。
"""

import math
import re

# ---------------- 事件类型（作用于标题，不区分大小写） ----------------
# 顺序有意义：一条标题命中多个类型时取第一个。纯行情词（price, drop, plunge, rally, crash 单独出现）不算事件。
FAMILY = [
    ("insolvency", r"insolven\w*|bankrupt\w*|chapter[- ]11|halt\w* withdraw\w*|suspend\w* withdraw\w*|paus\w* withdraw\w*"
                   r"|freez\w* withdraw\w*|withdrawals? (?:halt|suspen|pause|frozen|freez)\w*|default\w*|liquidity crisis"
                   r"|collaps\w*|shut\w* down|wind\w* down|exit scam"),
    ("depeg", r"depeg\w*|de-peg\w*|los\w* (?:its |the )?peg|peg (?:break|slip|loss)\w*"),
    # 修订 1（2026-12-08）：基础性威胁，动摇加密货币根基的新威胁（用户举例：AI 可能破解加密算法），放在被盗之前
    ("foundation", r"quantum\w*|cryptograph\w*|encrypt\w*|ECDSA|elliptic[- ]curve\w*|SHA-?256|double[- ]spend\w*"
                   # 修订 4：链本身的漏洞（CVE-2018-17144 的报道写作"Bitcoin Core … Bug""Worst Bitcoin Bug"）
                   r"|(?:bitcoin|ethereum|bitcoin core|geth|consensus|duplicate transaction) (?:\w+ ){0,1}bugs?|bugs? in (?:bitcoin|ethereum)"
                   r"|51% attack|chain split|consensus (?:bug|flaw|failure)|inflation bug"
                   r"|private keys? (?:exposed|leak\w*|crack\w*|brok\w*|derived|recover\w*)|signatures? (?:forg\w*|brok\w*|crack\w*)"
                   r"|(?:break|breaks|breaking|broke|broken|crack|cracks|cracked|cracking) (?:\w+'s )?(?:bitcoin|ethereum|the blockchain"
                   r"|blockchain|crypto\w*|encryption|cryptography|wallets?|keys?|signatures?)"),
    ("hack", r"hack\w*|exploit\w*|stolen|steal\w*|drain\w*|breach\w*|compromis\w*|attack\w*|heist"),
    ("delist", r"delist\w*|removal of (?:spot )?trading pairs?|will remove|cease trading"),
    ("legal", r"sue[sd]?|suing|lawsuits?|charge[sd]?|indict\w*|arrest\w*|probe[sd]?|investigat\w*|subpoena\w*|fine[sd]?"
              r"|penalt\w*|sanction\w*|wells notice|cease[- ]and[- ]desist|seiz\w*|raid\w*|bans?|banned|banning|crackdown"
              r"|prosecut\w*|convict\w*|sentenc\w*|guilty|enforcement action|class action"),
    ("fraud", r"scams?|fraud\w*|ponzi|rug ?pull\w*|rugg\w*|money laundering"),
    ("tech_threat", r"quantum|51% attack|vulnerab\w*|critical bug|security flaw|flaw\w*|bugs?"),
    ("halt_ops", r"halt\w*|suspend\w*|paus\w*|outage\w*|freez\w*|frozen|offline|downtime"),
    # 修订 3：提币受阻、挤兑、流动性 / 偿付压力
    ("withdrawal", r"(?:stop\w*|limit\w*|restrict\w*|blocks|blocked|blocking|delay\w*|disabl\w*) (?:\w+ ){0,3}withdraw\w*"
                   r"|withdraw\w* (?:\w+ ){0,2}(?:limit\w*|restrict\w*|delay\w*|issue\w*|problem\w*|complaint\w*|stuck"
                   r"|block\w*|disabl\w*|stop\w*)|(?:unable to|can'?t|cannot) withdraw\w*|bank[- ]runs?"
                   r"|liquidity (?:crunch|crisis|shortfall|issue\w*|problem\w*|concern\w*|fear\w*)"
                   r"|solvency (?:concern\w*|fear\w*|question\w*|issue\w*|doubt\w*|worr\w*)"),
]
FAMILY_RE = [(k, re.compile(rf"(?:^|\W)(?:{p})(?:\W|$)", re.I)) for k, p in FAMILY]

# 修订 4：基础性威胁里不算新进展的标题——问句、观点转述、辟谣式否定、防御和准备、行情与 NFT 杂音
FOUNDATION_COMMENTARY = re.compile(
    r"\?|^(?:can|could|will|would|is|are|does|do|should|what|how|why|when|who|here'?s|inside|explain\w*)\W"
    r"|(?:^|\W)(?:says?|said|thinks?|believes?|weighs? in|warns?|urges?|argues?|claims?|predicts?|reacts?|expects?"
    r"|experts?|analysts?|ceo|cto|founder|co-founder|vc|report says|according to|debate\w*|panic"
    r"|fears?|fud|fake|won'?t|unlikely|not|no impact|isn'?t|unrealistic|overblown|overhyped|myth\w*|solvable"
    r"|resistant|quantum[- ](?:safe|proof|resistant|ready|secure)|post-quantum|prepar\w*|plans?|upgrade\w*|BIP-?\d*"
    r"|propos\w*|track|advisory|board|(?<!bug )fix\w*|freez\w*|competition|survival|roadmap|migrat\w*|study (?!finds)"
    r"|quantum (?:cats?|leap)|ordinals?|inscriptions?|nfts?|collection|price|support|resistance|hurdle|record"
    r"|technical analysis|ta|warning|alert|alarm|anxiety|spotlight|center stage|theory|talk|dividing|priced in|discount"
    r"|signal|bullish|hype|raises?|invest\w*|bounty|prize|ransomware|liquidat\w*|levels?|dominance|etf|cost\w*|works|milestone|range|zone|barriers?|stereotypes|news|atm|police|sheriffs?)(?:\W|$)",
    re.I)
# 修订 4：基础性威胁要有具体的攻击、漏洞或研究突破；只出现 quantum、encrypt、cryptograph 这类泛词不算
FOUNDATION_DEV = re.compile(
    r"(?:^|\W)(?:double[- ]spend\w*|51% attack\w*|chain split|consensus (?:bug|flaw|failure)|inflation bug|vulnerab\w*|collision"
    r"|private keys? (?:exposed|leak\w*|crack\w*|brok\w*|derived|recover\w*)|signatures? (?:forg\w*|brok\w*|crack\w*)"
    r"|(?:break|breaks|breaking|broke|broken|crack|cracks|cracked|cracking) (?:\w+ )?(?:\w+'s )?(?:bitcoin|ethereum|blockchain"
    r"|crypto\w*|encryption|cryptography|ecc|ecdsa|rsa|wallets?|keys?|signatures?)"
    r"|breakthrough|qubits?|q-day|bugs?)(?:\W|$)", re.I)
# 修订 4：确凿的新进展（发布、突破、攻击已发生）。不看评论词；评论类标题在这种进展后 7 天内也算（见 r12_news_events）
FOUNDATION_STRONG = re.compile(
    r"(?:^|\W)(?:(?:unveil\w*|debut\w*|reveal\w*|announc\w*|achiev\w*|launch\w*) (?:\w+ ){0,4}(?:chip|breakthrough|qubits?"
    r"|supremacy|quantum computer)|breakthrough|supremacy|(?:suffer\w*|hit by|hit with|reels? from|launch\w*) (?:\w+ ){0,3}"
    r"(?:51% attack|double[- ]spend\w*)|51% attack confirmed|(?:cracks?|cracked|breaks|broke) (?:\w+ ){0,2}(?:\d+-bit )?"
    r"(?:ecc|ecdsa|rsa|encryption|(?:private|simplified|\d+-bit(?: ecc)?) keys?))(?:\W|$)", re.I)
FOUNDATION_NEG = re.compile(r"(?:^|\W)(?:not|no|isn'?t|won'?t|hasn'?t|never)(?:\W|$)", re.I)
FOUNDATION_ANCHOR_DAYS = 7
FOUNDATION_TOPIC = re.compile(r"quantum|qubits?|q-day|encrypt\w*|cryptograph\w*|ecdsa|51% attack|double[- ]spend\w*|inflation bug",
                              re.I)   # 锚点后补回的评论必须是同一话题

# 修订 4：回顾、复盘类报道（说的是已经发生过的事）
RETRO = re.compile(
    r"(?:^|\W)(?:anniversar\w*|\d+ years? (?:after|since|ago|later|on)|(?:a|one|two|three) years? (?:after|since|ago|later|on)"
    r"|months? (?:after|since|later)|looking back|look back|retrospective|post-?mortem|documentary|docuseries|book|film"
    r"|movie|memoir|lessons? (?:from|learned)|what went wrong|root (?:of|cause)"
    r"|behind the (?:collapse|fall|downfall|hack|implosion))(?:\W|$)", re.I)
RETRO_ADJ = r"(?:collapsed|defunct|now-defunct|bankrupt|insolvent|failed|fallen|disgraced)\s+(?:crypto\s+)?(?:exchange\s+|lender\s+|firm\s+|platform\s+)?"
RETRO_PROC = r"(?:['’]s)?\s+(?:debtors?|creditors?|estate|trustees?|examiners?|liquidators?|administrators?|bankruptcy (?:estate|court|judge|plan|case|proceedings))"

# 反向信号：辟谣、补救、和解。命中后本条视为反向，加入同一标的最近一条存续事件线。
REVERSE = [
    ("deny", r"denie[sd]|deny\w*|refut\w*|debunk\w*|false (?:report|rumor)\w*|fake news|not (?:hacked|insolvent)|funds are safe|rumou?rs? (?:false|untrue)"
             r"|dismiss\w* (?:the )?(?:rumou?rs?|reports?|speculation|fears?|concerns?|fud)"),   # 修订 5：驳斥传闻是否认，不是结案
    ("remedy", r"resum\w*|reimburs\w*|refund\w*|recover\w* (?:\$|\d|stolen|funds|assets|deposits|users)|funds? recovered"
               r"|return\w* (?:stolen |the )?funds|funds returned|compensat\w*"
               r"|reopen\w*|restor\w*|unfreez\w*|bail\w*|rescue\w*|relaunch\w*|patch\w*|fix\w*"),
    ("settle", r"settle\w*|settlement|dismiss\w* (?:the |an? |all |its |his |their )?(?:\w+ ){0,2}(?:case|lawsuit|suit|charges?|complaint|claims?|appeal|indictment)s?"
               r"|(?:case|lawsuit|suit|charges?|complaint|indictment)s? (?:\w+ ){0,3}dismissed|drops? (?:case|lawsuit|charges|probe)|lift\w* (?:the )?ban|acquit\w*|wins? (?:case|lawsuit)|clos\w* (?:the )?(?:case|probe|investigation)"),
]
REVERSE_RE = [(k, re.compile(rf"(?:^|\W)(?:{p})(?:\W|$)", re.I)) for k, p in REVERSE]

# 实质程度：2 = 已发生损失或行动；1 = 有细节或金额、或机构正式步骤；0 = 传闻、警告、可能性。
SUBST2 = re.compile(r"(?:^|\W)(?:hacked|exploited|stolen|drained|breached|sued|sues|charged|charges|indicted|arrested"
                    r"|fined|seized|raided|banned|bans|halts|halted|suspends|suspended|pauses|paused|freezes|froze|frozen"
                    r"|files? for bankruptcy|filed for bankruptcy|bankrupt|insolvent|collapsed?|collapses|delist\w*|depegged|depegs|de-pegs|de-pegged"
                    r"|loses peg|lost peg|shuts? down|shut down|convicted|sentenced|pleads? guilty|removal of"
                    r"|suffers?|suffered|loses|lost|loot\w*|siphon\w*)(?:\W|$)", re.I)
SUBST0 = re.compile(r"(?:^|\W)(?:warns?|warning|could|may|might|risk\w*|threat\w*|fears?|concerns?|rumou?r\w*|reportedly"
                    r"|allegedly|potential\w*|possible|possibility|considers?|weighs?|mulls?|plans? to|proposes?|calls? for"
                    r"|urges?|says .* should|what if|explained|explainer)(?:\W|$)|\?", re.I)
# 修订 3：只有提币、挤兑才让系统性机构优先于单币（"XRP Faces Liquidity Crunch on Binance" 是 XRP 的事）
WD_RUN = re.compile(r"withdraw\w*|bank[- ]runs?", re.I)
# 修订 3："停止 / 限制 … 提币"算已发生
WD_ACT = re.compile(r"(?:^|\W)(?:stops?|stopped|stopping|limits|limited|limiting|restricts|restricted|restricting|blocks|blocked"
                    r"|disables|disabled) (?:\w+ ){0,3}withdraw\w*", re.I)
AMOUNT = re.compile(r"\$\s?(\d+(?:\.\d+)?)\s?(k|m|b|thousand|million|billion)\b", re.I)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}

# 来源等级（标题线索）：4 政府、监管、法院为行动方；3 当事方官方确认；1 行业媒体（默认）；0 传闻。
GOV = re.compile(r"(?:^|\W)(?:SEC|CFTC|DOJ|FBI|IRS|OFAC|FinCEN|FCA|BaFin|FSA|FSC|PBoC|PBOC|ESMA|MAS|SFC|NYDFS"
                 r"|(?i:treasury|courts?|judges?|regulators?|government|ministry|central bank|police|prosecutors?|authorities"
                 r"|lawmakers?|congress|senate|parliament|attorney general|state of|department of justice|interpol|europol))(?:\W|$)")
OFFICIAL = re.compile(r"(?:^|\W)(?:confirms?|confirmed|announces?|announced|official\w*|statement|says it|notice of|will delist|"
                      r"binance will|binance futures will)(?:\W|$)", re.I)
RUMOR = re.compile(r"(?:^|\W)(?:rumou?r\w*|reportedly|unconfirmed|speculat\w*|allegedly|sources say|leak\w*)(?:\W|$)", re.I)

# ---------------- 标的 ----------------
# 系统性实体（修订 2）：按具体机构分线，不再所有系统性消息共用一条线。
# 机构名不区分大小写，缩写区分。命中机构即为 S 组，事件线的标的键就是机构名。
SYS_INST = {
    "Binance": r"(?i:binance)", "Coinbase": r"(?i:coinbase)", "FTX": r"FTX|(?i:alameda)", "OKX": r"OKX|(?i:okex)",
    "Kraken": r"(?i:kraken)", "Bybit": r"(?i:bybit)", "Huobi": r"(?i:huobi)|HTX", "Bitfinex": r"(?i:bitfinex)",
    "BitMEX": r"(?i:bitmex)", "KuCoin": r"(?i:kucoin)", "Gemini": r"(?i:gemini)(?! (?i:ai|model|chatbot))",
    "Crypto.com": r"(?i:crypto\.com)", "Celsius": r"(?i:celsius)", "Voyager": r"(?i:voyager)", "BlockFi": r"(?i:blockfi)",
    "Genesis": r"(?i:genesis)(?! (?i:block))", "MtGox": r"(?i:mt\.? ?gox)", "Silvergate": r"(?i:silvergate)",
    "SignatureBank": r"(?i:signature bank)", "Grayscale": r"(?i:grayscale)|GBTC",
    "Tether": r"(?i:tether)|USDT", "USDC": r"USDC|Circle", "BUSD": r"BUSD|(?i:paxos)", "DAI": r"DAI|(?i:makerdao)",
    "Terra": r"(?i:terrausd|terra)|UST",
}
SYS_INST_RE = [(k, re.compile(rf"(?:^|\W)(?:{p})(?:\W|$)")) for k, p in SYS_INST.items()]
# 链本身（只用于基础性威胁）：Bitcoin、Ethereum，排除 Bitcoin Cash/Gold/SV、Ethereum Classic 等分叉币
CHAIN_CORE = {"BTC": r"(?i:bitcoin)(?!\W*(?i:cash|gold|sv|diamond|private))|BTC",
              "ETH": r"(?i:ethereum|ether)(?!\W*(?i:classic|name service|pow))|ETH"}
CHAIN_CORE_RE = [(k, re.compile(rf"(?:^|\W)(?:{p})(?:\W|$)")) for k, p in CHAIN_CORE.items()]
# 泛指加密市场 + 主要辖区政府行动 → 系统性，标的键是辖区
BROAD_CRYPTO = re.compile(r"(?:^|\W)(?:crypto\w*|digital assets?|virtual (?:assets?|currenc\w+)|exchanges|bitcoin|stablecoins?)(?:\W|$)", re.I)
MAJOR_JURIS = {"US": r"US|U\.S\.|United States|America\w*|SEC|CFTC|DOJ|Treasury|Fed|Federal Reserve|Congress|Senate",
               "China": r"China|Chinese|PBoC|PBOC|Beijing", "EU": r"EU|European|ESMA", "UK": r"UK|Britain|British|FCA",
               "Japan": r"Japan\w*", "Korea": r"(?:South )?Korea\w*", "India": r"India\w*", "Russia": r"Russia\w*"}
MAJOR_JURIS_RE = [(k, re.compile(rf"(?:^|\W)(?:{p})(?:\W|$)")) for k, p in MAJOR_JURIS.items()]
SYSTEMIC_FAMILIES = {"legal", "insolvency", "tech_threat", "halt_ops", "depeg", "foundation", "withdrawal"}
# 兼容旧名：任一系统性实体
SYSTEMIC = re.compile("|".join(rx.pattern for _, rx in SYS_INST_RE + CHAIN_CORE_RE))

# 单币标的：代码只认全大写、长度 ≥ 3；名称不区分大小写、长度 ≥ 4。下面这些容易和英文单词或泛称混淆，不认。
AMBIGUOUS = {
    "ONE", "NEAR", "GAS", "KEY", "LINK", "ATOM", "SAND", "BEAM", "COMP", "DASH", "GALA", "HIGH", "LOOM", "MASK", "POND",
    "RARE", "REEF", "SUN", "TRU", "WIN", "ACE", "ACT", "AI", "ALT", "ANT", "APE", "ARK", "BAND", "BOND", "CAKE", "CELO",
    "CITY", "COS", "COTI", "DATA", "DOGE", "EDU", "ENJ", "FARM", "FIRE", "FLOW", "FOR", "FUN", "GLM", "GMT", "HARD",
    "HOT", "ICE", "IDEX", "JOE", "KEEP", "LIT", "LOKA", "MAGIC", "MAV", "MBL", "MOVE", "NEO", "NFT", "NOT", "OAX",
    "OGN", "OM", "ONG", "OOKI", "PEOPLE", "PHB", "POLS", "PORTAL", "POWR", "PROM", "PUNDIX", "QI", "RAD", "RAY",
    "REAL", "REN", "REQ", "RIF", "ROSE", "SAFE", "SANTOS", "SFP", "SKL", "SNT", "SOLO", "STEEM", "STORJ", "STRAX",
    "SUPER", "SUSHI", "SYS", "TIME", "TOKEN", "TRB", "TURBO", "UMA", "UNFI", "USTC", "UTK", "VET", "VIC", "VITE",
    "WAVES", "WAXP", "WING", "WOO", "XAI", "XVG", "YGG", "ZEN", "BIO", "TAO", "SIGN", "MEME", "TRUMP", "PEPE",
    "MOODENG", "BANANA", "OMNI", "SAGA", "ARB", "OP", "SEI", "SUI", "TON", "APT", "CHZ", "MANA", "AXS", "ALICE",
    "AUDIO", "BAT", "BEL", "BLUR", "C98", "CHESS", "CTSI", "CVC", "DENT", "DUSK", "FIDA", "FORTH", "GHST", "HOOK",
    "ID", "ILV", "JASMY", "KAVA", "LEVER", "LPT", "LQTY", "MDT", "MTL", "NKN", "NMR", "ORN", "PERP", "PYR", "QUICK",
    "RLC", "RSR", "SLP", "SPELL", "STG", "STMX", "SXP", "TLM", "TWT", "VOXEL", "WRX",
    "USD", "USDT", "USDC", "BUSD", "DAI", "TUSD", "FDUSD", "EUR", "GBP", "AUD", "TRY", "BRL", "BTC", "ETH",
    "CEO", "CTO", "SEC", "DOJ", "FBI", "IRS", "ETF", "NFTS", "DAO", "DEX", "CEX", "API", "KYC", "AML", "IPO", "USA",
    "NEW", "THE", "AND", "ALL", "BIG", "TOP", "WAR", "LAW", "TAX", "BAN", "HACK", "SCAM",
    "ATM", "CYBER",   # 修订 5：Bitcoin ATM、cyber 犯罪
}
NAME_STOP = {"chain", "network", "protocol", "finance", "token", "coin", "swap", "bridge", "wallet", "exchange", "labs",
             "capital", "markets", "money", "cash", "gold", "silver", "bank", "world", "global", "united", "first", "open",
             "safe", "true", "real", "smart", "super", "magic", "people", "story", "hyper", "sonic", "linea", "base",
             "blast", "polygon labs", "solana labs",
             # 修订 5（2026-12-09）：代币名就是普通英文单词，在标题里多半不是指该项目（抽样核对过）
             "near", "saga", "rose", "across", "movement", "momentum", "gain", "status", "sign", "flow", "swipe",
             "portal", "terminal", "opinion", "scroll", "treasure", "ramp", "mover", "lighter", "strike", "optimism",
             "mirror", "beam", "metronome"}
# 系统性实体本身不再进 A 组（BTC、ETH 和稳定币在 S 组）。
A_EXCLUDE = {"BTC", "ETH", "USDT", "USDC", "BUSD", "DAI", "TUSD", "FDUSD", "USDP", "PAX", "UST", "WBTC", "WETH", "STETH"}

# ---------------- 事实类型（规则方案 v2） ----------------
FACT_RE = [   # 顺序有意义，取第一个命中的
    ("withdrawal_halt", re.compile(r"(?:^|\W)(?:halt\w*|suspend\w*|paus\w*|freez\w*|frozen|stop\w*|limit\w*|restrict\w*|block(?:s|ed|ing)|disabl\w*)"
                                   r"[’'\"]?\s+(?:\w+ ){0,3}withdraw\w*|withdraw\w* (?:\w+ ){0,2}(?:halt|suspen|paus|frozen|freez|stop|block|disabl)\w*"
                                   r"|bank[- ]runs?", re.I)),
    ("insolvency", re.compile(r"(?:^|\W)(?:insolven\w*|bankrupt\w*|chapter[- ]11|collaps\w*|default\w*|liquidity crisis|exit scam"
                              r"|shut\w* down|wind\w* down)(?:\W|$)", re.I)),
    ("depeg", re.compile(r"(?:^|\W)(?:depeg\w*|de-peg\w*|los\w* (?:its |the )?peg|peg (?:break|slip|loss)\w*)(?:\W|$)", re.I)),
    ("arrest", re.compile(r"(?:^|\W)(?:arrest\w*|indict\w*|extradit\w*|detain\w*|custody|jailed)(?:\W|$)", re.I)),
    ("conviction", re.compile(r"(?:^|\W)(?:convict\w*|sentenc\w*|guilty|verdict)(?:\W|$)", re.I)),
    ("enforcement", re.compile(r"(?:^|\W)(?:sue[sd]?|suing|lawsuits?|charge[sd]?|fine[sd]?|penalt\w*|sanction\w*|wells notice"
                               r"|cease[- ]and[- ]desist|seiz\w*|raid\w*|bans?|banned|banning|crackdown|prosecut\w*|enforcement action"
                               r"|class action)(?:\W|$)", re.I)),
    ("investigation", re.compile(r"(?:^|\W)(?:probe[sd]?|investigat\w*|subpoena\w*|inquir\w*|scrutin\w*)(?:\W|$)", re.I)),
]
FAMILY_FACT = {"hack": "hack", "tech_threat": "hack", "foundation": "core_bug", "fraud": "fraud", "delist": "delist",
               "halt_ops": "outage"}
FOUNDER = re.compile(r"(?:^|\W)(?:founder|co-founder|cofounder|CEO|chief executive|boss|Changpeng Zhao|CZ|Bankman-Fried|SBF"
                     r"|Do Kwon|Mashinsky|Su Zhu|Kyle Davies|Arthur Hayes|Justin Sun|Brian Armstrong)(?:\W|$)")
HIGH_CONF_FACTS = {"withdrawal_halt", "insolvency", "depeg"}


def fact(title: str, fam: str | None, subst: int) -> str | None:
    """消息陈述的事实类型；传闻、警告（实质 0）不算事实。"""
    if fam is None or subst < 1:
        return None
    if fam in ("foundation", "hack", "tech_threat", "delist", "fraud"):
        return FAMILY_FACT[fam]
    hit = next((k for k, rx in FACT_RE if rx.search(title)), None)
    return hit or FAMILY_FACT.get(fam) or ("enforcement" if fam == "legal" else fam)


HC_VERB = {   # 高确定事实必须是机构作主语的动词句；"X 的崩盘""after X collapse"这类名词用法不算
    "withdrawal_halt": r"(?:\w+ ){0,3}(?:halts?|halted|halting|suspends?|suspended|suspending|pauses?|paused|pausing|freezes|froze"
                       r"|stops?|stopped|stopping|limits|limited|limiting|restricts|restricted|blocks|blocked|disables|disabled)"
                       r"[’'\"]?\s+(?:\w+ ){0,3}withdraw\w*",
    "insolvency": r"(?:\w+ ){0,3}(?:files?|filed|filing) (?:\w+ ){0,2}(?:bankruptcy|chapter[- ]11|insolvency)"
                  r"|(?:is |declared |declares |goes |went )(?:\w+ )?(?:bankrupt|insolvent)|collapses|collapsed",
    "depeg": r"(?:\w+ ){0,3}(?:depegs|depegged|de-pegs|de-pegged|loses (?:its )?(?:\$1 )?peg|lost (?:its )?peg)",
}
PERSON_ACT = re.compile(r"(?:^|\W)(?:arrested|indicted|detained|extradited|charged with|charges against|files? (?:\d+ )?charges"
                        r"|(?:SEC|CFTC|DOJ|FBI|prosecutors?|authorities|police|regulators?) (?:\w+ ){0,2}(?:charges?|sues?|sued))(?:\W|$)", re.I)
ROUNDUP = re.compile(r"(?:^|\W)(?:this week|law decoded|the daily|crypto biz|weekly|recap|roundup|newsletter|week in review)(?:\W|$)", re.I)
PERSON_NOT = re.compile(r"(?:^|\W)(?:dismiss\w*|bid|fails?|reject\w*|denie[sd]|mull\w*|consider\w*|seek\w*|challeng\w*|what \w+ charges"
                        r"|aide|ex-\w+ cfo|parents|claw back)(?:\W|$)", re.I)


def high_conf(title: str, fct: str | None, subst: int, sys_ent: str | None) -> bool:
    """直接执行用的高确定事实（被盗的金额门槛在执行层判断）。
    要求：实质 2；没有问句、传闻、警告措辞；只点名一家系统性机构；动作以动词句出现，主语是这家机构（机构名后 0～3 个词内）。"""
    if subst < 2 or fct is None or sys_ent not in SYS_INST or SUBST0.search(title) or RUMOR.search(title) or ROUNDUP.search(title):
        return False
    if sum(1 for _, rx in SYS_INST_RE if rx.search(title)) > 1:   # 同时点名两家以上机构，分不清是谁出事
        return False
    ent = SYS_INST[sys_ent]
    if fct in HC_VERB:
        return bool(re.search(rf"(?:^|\W)(?:{ent})(?:['’]s)?\s+(?:{HC_VERB[fct]})(?:\W|$)", title, re.I))
    if fct in ("arrest", "enforcement"):
        return (bool(FOUNDER.search(title)) and bool(PERSON_ACT.search(title)) and not PERSON_NOT.search(title)
                and reverse(title) is None)
    return False


# ---------------- 事件线 ----------------
THREAD_IDLE_DAYS = 14          # 最后一条消息之后 14 天没有新消息，事件线结束
FAMILY_GROUP = {               # 归线用的大类：同一标的、同一大类才并成一条线
    "foundation": "foundation",
    "hack": "security", "tech_threat": "security",
    "legal": "legal", "fraud": "legal",
    "insolvency": "solvency", "halt_ops": "solvency", "depeg": "solvency", "withdrawal": "solvency",
    "delist": "delist",
}

# ---------------- H(t) 打分表（写定，不拟合） ----------------
H_SUBST = {0: 1.0, 1: 2.0, 2: 3.0}                 # 截至 t 的最高实质程度
H_TIER = {0: 0.0, 1: 0.0, 2: 0.5, 3: 1.0, 4: 1.5}  # 截至 t 的最高来源等级
H_ESCALATION_STEP, H_ESCALATION_CAP = 0.5, 1.5     # 每次升级（等级或实质创新高）+0.5，最多 +1.5
H_BREADTH_N, H_BREADTH_HOURS, H_BREADTH = 3, 72, 0.5  # 过去 72 小时 ≥ 3 条消息 +0.5
H_SCALE = [(0.5, 2.0), (0.1, 1.0)]                 # 损失金额 ÷ 前 30 天日均成交额 ≥ 0.5 → +2，≥ 0.1 → +1；未知 0
H_REVERSE = {"deny": -1.5, "remedy": -2.0, "settle": -3.0}  # 累加；settle 之后事件线结束
H_ACTIVE = 4.0                                      # H ≥ 4 记为"高威胁"（描述用，不参与主检验）


def h_score(max_subst: int, max_tier: int, n_escalations: int, n_recent: int, scale: float | None,
            reverses: list[str]) -> float:
    h = H_SUBST[max_subst] + H_TIER[max_tier]
    h += min(H_ESCALATION_STEP * n_escalations, H_ESCALATION_CAP)
    h += H_BREADTH if n_recent >= H_BREADTH_N else 0.0
    if scale is not None and math.isfinite(scale):
        h += next((v for thr, v in H_SCALE if scale >= thr), 0.0)
    h += sum(H_REVERSE[r] for r in reverses)
    return max(h, 0.0)


# ---------------- 单条消息编码 ----------------

def _family_raw(title: str) -> str | None:
    return next((k for k, rx in FAMILY_RE if rx.search(title)), None)


def foundation_strong(title: str) -> bool:
    """修订 4：基础性威胁的确凿新进展（不要求点名 Bitcoin，用作后续评论的锚点）。"""
    return (_family_raw(title) == "foundation" and bool(FOUNDATION_STRONG.search(title))
            and not FOUNDATION_NEG.search(title))


def foundation_commentary(title: str) -> bool:
    """修订 4：命中基础性威胁、但只是评论或泛泛提到的标题。"""
    return _family_raw(title) == "foundation" and not foundation_strong(title) and (
        bool(FOUNDATION_COMMENTARY.search(title)) or not FOUNDATION_DEV.search(title))


def family(title: str) -> str | None:
    fam = _family_raw(title)
    if fam == "foundation" and foundation_commentary(title):
        return None   # 修订 4：评论、泛泛提到不算事件，也不落到其他类型（新进展后 7 天内的评论在 r12_news_events 里补回）
    return fam


RETRO_YEAR = re.compile(r"(?:(?:in|from|of|as early as) (20[0-2]\d)|(20[0-2]\d) (?:hack|heist|exploit|attack|collapse"
                        r"|bankruptcy|crash|ban|breach|theft))(?:\W|$)", re.I)


def retrospective(title: str, year: int, ent: str | None, fam: str | None = None) -> bool:
    """修订 4：回顾、复盘类报道。反思类词；"in 2016""2016 hack"这类往年事件；
    偿付、安全类且是系统性机构时，还认"已倒闭的 X""X 的债务人 / 债权人"（新的法律行动不算回顾）。"""
    if RETRO.search(title):
        return True
    if any(int(a or b) < year for a, b in RETRO_YEAR.findall(title)):
        return True
    if ent in SYS_INST and FAMILY_GROUP.get(fam) in {"solvency", "security"}:
        e = SYS_INST[ent]
        if re.search(rf"(?i:{RETRO_ADJ})(?:{e})(?:\W|$)", title) or re.search(rf"(?:^|\W)(?:{e})(?i:{RETRO_PROC})(?:\W|$)", title):
            return True
    return False


def reverse(title: str) -> str | None:
    return next((k for k, rx in REVERSE_RE if rx.search(title)), None)


def substance(title: str) -> int:
    if SUBST2.search(title) or WD_ACT.search(title):
        return 2
    if SUBST0.search(title):
        return 0
    return 1 if AMOUNT.search(title) or family(title) in {"legal", "insolvency", "delist", "depeg", "hack", "foundation",
                                                         "withdrawal"} else 0


GOV_SOURCES = {"sec", "cftc", "doj"}   # 修订 5
CORE_ADVISORY = re.compile(r"(?:^|\W)(?:CVE-\d{4}-\d+|vulnerab\w*|disclosure|security advisor\w*|security issue|bug)(?:\W|$)", re.I)


def tier(title: str, source: str) -> int:
    if source in GOV_SOURCES:
        return 4
    if source in ("binance_delist", "bitcoincore"):
        return 3
    if GOV.search(title):
        return 4
    if RUMOR.search(title):
        return 0
    if OFFICIAL.search(title):
        return 3
    return 1


def amount_usd(title: str) -> float | None:
    m = AMOUNT.search(title)
    return float(m.group(1)) * SCALE[m.group(2).lower()] if m else None


BAN = re.compile(r"(?:^|\W)(?:bans?|banned|banning|crackdown|cracks? down|outlaw\w*|prohibit\w*)(?:\W|$)", re.I)


def _leftmost(title: str, pats) -> str | None:
    hits = [(m.start(), k) for k, rx in pats if (m := rx.search(title))]
    return min(hits)[1] if hits else None


def systemic_entity(title: str, fam: str | None) -> str | None:
    """系统性事件的标的键（修订 2）。

    1. 基础性威胁且点名 Bitcoin / Ethereum → "BTC" / "ETH"；
    2. 标题点名系统性机构（交易所、稳定币、借贷平台、Grayscale）→ 标题里最靠前的那个机构（通常是主语）；
    3. 主要辖区对加密市场整体采取行动（法律、运营中断类，行动方是政府、监管、法院，或标题是禁令、打击）→ "GOV:辖区"。
    只是顺带提到 Bitcoin 的犯罪、诈骗新闻不算。下架类不算系统性。
    """
    if fam is None or fam == "delist":
        return None
    if fam == "foundation" and (core := _leftmost(title, CHAIN_CORE_RE)):
        return core
    if inst := _leftmost(title, SYS_INST_RE):
        return inst
    if fam in {"legal", "halt_ops"} and (GOV.search(title) or BAN.search(title)) and BROAD_CRYPTO.search(title):
        j = _leftmost(title, MAJOR_JURIS_RE)
        return f"GOV:{j}" if j else None
    return None


def is_systemic(title: str, fam: str | None) -> bool:
    return systemic_entity(title, fam) is not None


def group(title: str, fam: str | None, a_tokens: list[str], source: str) -> str | None:
    """S（系统性）、A（单币）或 None（对应不到标的，丢弃）。

    标题里有 A 组代币时以单币为准（"SEC sues Ripple over XRP" → XRP；"Ethereum 上的某协议被盗" → 该协议代币），
    例外：交易所倒闭、稳定币脱锚（insolvency、depeg）且点名系统性机构；基础性威胁（foundation）且点名 Bitcoin / Ethereum。
    下架公告和下架类新闻只算单币。
    """
    if fam is None:
        return None
    sys_ent = None if source == "binance_delist" else systemic_entity(title, fam)
    sys_over_a = sys_ent and ((fam in {"insolvency", "depeg"} and sys_ent in SYS_INST)
                              or (fam == "withdrawal" and sys_ent in SYS_INST and WD_RUN.search(title))
                              or (fam == "foundation" and sys_ent in CHAIN_CORE))
    if a_tokens and not sys_over_a:
        return "A"
    return "S" if sys_ent else None
