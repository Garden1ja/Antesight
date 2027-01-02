-- Advice mode: what the agent would do is shown in the strip above the joker
-- slots and on the cards it means, and the player plays. Nothing here
-- changes the run: the agent reads the state (az_state without settling) and
-- sends its advice (az_advice, below). With advice only outside the blinds
-- (bot.lua's `outside`) it reads on while the player plays hands, but sends
-- nothing.
--
-- In a run that is played to be watched, the agent's own choices can be marked
-- in the same way for a moment before they are made (A.point; az_show's `look`).
--
-- Every state of the run has a key (A.key). Advice names the key of the state
-- it is for, is taken only while the game still has that key, and goes as
-- soon as the key changes, before the next frame is drawn: what is shown is
-- never about an earlier state. Selecting cards and moving hand cards around
-- keep the key, so the player can do both with the advice standing. Cards are
-- named by number (sort_id), not by place, for the same reason.

local A = {
  now = nil,     -- the advice shown: {key, best, others, more, by, odds} or {key, say}
  marks = {},    -- [card or button] = {text, colour}: what is drawn on the cards
  old = {},      -- ... and what is still drawn for a moment, of the choice just made (A.pointed)
  epoch = 0,     -- how often the game went to work (an action, a deal) in this turn
  card = {},     -- [number] = card, and
  number = {},   -- [card] = number, as the last dump numbered them
}
AZB.advice = A

-- Words ---------------------------------------------------------------------

local function english() return not (G.SETTINGS and G.SETTINGS.language) or G.SETTINGS.language:sub(1, 2) == 'en' end

-- The mod's own words; everything else is in the game's (A.word).
local OWN = {
  zh_CN = {
    ['or: '] = '备选：', ['choice: '] = '推荐：', ['only move'] = '只有这一步', ['searching...'] = '搜索中…', ['thinking...'] = '思考中…',
    ['starting...'] = '正在启动…', ['loading the model...'] = '正在加载模型…',
    ['search: beats the blind in %d%% of tries'] = '搜索：约 %d%% 能过盲注',
    ['last hand: clears the blind %d%% of the time'] = '最后一手：约 %d%% 能过盲注',
    ['last hand: this clears the blind'] = '最后一手：这样能过盲注',
    ['clears just as surely and leaves $%s more'] = '同样必过盲注，还能多留 $%s',
    ['in this order'] = '按这个顺序', ['Reorder jokers'] = '调整小丑顺序', ['Reorder hand'] = '调整手牌顺序',
    ['Leave shop'] = '离开商店', ['face-down card'] = '面朝下的牌', ['%d cards'] = '%d 张牌',
    ['Off'] = '关', ['Full advice'] = '完整建议', ['Outside blinds'] = '局外建议', ['Auto-play'] = '自动打牌',
    ['no advice while you play hands'] = '局外建议：打牌时不提示',
    ['cannot read this state: no advice here'] = '读不懂这个局面，这里没有建议',
    ['the run is won: no advice for Endless Mode'] = '已经通关：无尽模式没有建议', ['the run is over'] = '这一局结束了',
    ['handed back to you'] = '交还给你',
    ['Search (stronger, pauses to think)'] = '搜索（更强，会停下来想）', ['Bot speed'] = '自动打牌的倍速', ['Bot runs count'] = '自动打的局算数',
    ['Wins, losses, stats, stake progress, unlocks, discoveries'] = '胜负、统计、赌注进度、解锁、发现', ['and achievements are saved to your profile'] = '和成就都记进你的存档',
    ['Antesight does not play challenge runs'] = 'Antesight 不打挑战', ['The run is over'] = '这一局结束了',
    ['won the run'] = '这一局通关了', ['won the run (ante %d)'] = '通关（底注 %d）', ['lost the run at ante %d'] = '这一局输在底注 %d',
    ['paused (close the menu to go on)'] = '已暂停（关掉菜单就继续）', ['the only move'] = '只有这一步', ['search'] = '搜索',
    ['last-hand guard'] = '最后一手保底', ['%d%% sure'] = '把握 %d%%',
    ['stopped: %s'] = '停下了：%s', ['the bot does not answer'] = '程序没有回应', ['the bot did not start (see the folder logs in Antesight)'] = '程序没有启动起来（看 Antesight 文件夹里的 logs）',
    ['the program ended with an error (see the folder logs in Antesight)'] = '程序出错退出了（看 Antesight 文件夹里的 logs）',
    ['The program is missing. Get the full package (Antesight-...-windows.zip), not the source code, from'] = '缺少运行程序。请下载完整安装包 Antesight-…-windows.zip，不要下载源码：',
    ['Another program uses the port that Antesight needs (12346)'] = 'Antesight 要用的端口 12346 被别的程序占用了',
    ['Made for Balatro %s. This is %s: it may stop or give wrong advice'] = '只支持游戏版本 %s，现在是 %s：可能会停下或给错建议',
    ['little memory: %d of %d search processes, so it is slow'] = '内存不足，搜索进程只开了 %d/%d 个，会比较慢；内存空出来后会自动增加',
    ['the new search setting starts after this step'] = '新的搜索档位在这一步算完后生效',
    ['no memory for the chosen search: a smaller one goes on'] = '内存不足，开不了选的搜索，先用小一档的',
    ['the simulator cannot play this run'] = '模拟器打不了这一局（有别的模组的牌或规则，或是挑战）', ['the simulator misread the game'] = '模拟器读错了局面',
    ['the game did not do what the simulator expected'] = '游戏的结果和模拟器推算的不一样', ['too many decisions'] = '这一局太长了',
    ['the policy has no legal action'] = '没有能做的动作', ['the game did not show the win'] = '游戏没有显示通关画面',
    ['the game refused the bot\'s action'] = '游戏没有接受这一步', ['the game did not finish the bot\'s action'] = '游戏没有做完这一步',
    ['Search'] = '搜索', ['No search'] = '不搜索',
    ['Deep search could not start. Using Search.'] = '深度搜索启动失败，已切到“搜索”',
    ['Deep search ran out of memory. Using No search.'] = '深度搜索中途内存不足，已切到“不搜索”',
    ['Low memory before deep search. Using Search.'] = '内存不足，深度搜索未启动，已切到“搜索”',
    ['Search mode'] = '档位',
    ['Experimental deep search'] = '实验性深度搜索',
    ['Light search'] = '轻度搜索',
    ['Deep is experimental. Not recommended for everyday play.'] = '深度搜索为实验性功能，不推荐日常使用。',
    ['Full advice: at every step, and you play'] = '完整建议：每一步都提示，由你自己打',
    ['Outside blinds: the same, but not while you play hands'] = '局外建议：商店、卡包、选盲注等照样提示，打牌时不提示',
    ['Auto-play: the run counts (Mods > Antesight > Config)'] = '自动打牌：这一局算数（模组 > Antesight > 配置）',
    ['Auto-play: from there the run does not count (Mods > Antesight > Config)'] = '自动打牌：从那时起这一局不算数（模组 > Antesight > 配置）',
    ['The run no longer counts'] = '这一局已经不算数了', ['   (this run does not count)'] = '   （这一局不算数）',
    ['Game %d of %d'] = '第 %d 局，共 %d 局', ['Game %d'] = '第 %d 局', ['won in a row: %d'] = '已连胜 %d 局', ['seed %s'] = '种子 %s',
    ['replayed from its seed'] = '按种子重放',
  },
  zh_TW = {
    ['or: '] = '備選：', ['choice: '] = '推薦：', ['only move'] = '只有這一步', ['searching...'] = '搜尋中…', ['thinking...'] = '思考中…',
    ['starting...'] = '正在啟動…', ['loading the model...'] = '正在載入模型…',
    ['search: beats the blind in %d%% of tries'] = '搜尋：約 %d%% 能過盲注',
    ['last hand: clears the blind %d%% of the time'] = '最後一手：約 %d%% 能過盲注',
    ['last hand: this clears the blind'] = '最後一手：這樣能過盲注',
    ['clears just as surely and leaves $%s more'] = '同樣必過盲注，還能多留 $%s',
    ['in this order'] = '按這個順序', ['Reorder jokers'] = '調整小丑順序', ['Reorder hand'] = '調整手牌順序',
    ['Leave shop'] = '離開商店', ['face-down card'] = '面朝下的牌', ['%d cards'] = '%d 張牌',
    ['Off'] = '關', ['Full advice'] = '完整建議', ['Outside blinds'] = '局外建議', ['Auto-play'] = '自動打牌',
    ['no advice while you play hands'] = '局外建議：打牌時不提示',
    ['cannot read this state: no advice here'] = '讀不懂這個局面，這裡沒有建議',
    ['the run is won: no advice for Endless Mode'] = '已經通關：無盡模式沒有建議', ['the run is over'] = '這一局結束了',
    ['handed back to you'] = '交還給你',
    ['Search (stronger, pauses to think)'] = '搜尋（更強，會停下來想）', ['Bot speed'] = '自動打牌的倍速', ['Bot runs count'] = '自動打的局算數',
    ['Wins, losses, stats, stake progress, unlocks, discoveries'] = '勝負、統計、賭注進度、解鎖、發現', ['and achievements are saved to your profile'] = '和成就都記進你的存檔',
    ['Antesight does not play challenge runs'] = 'Antesight 不打挑戰', ['The run is over'] = '這一局結束了',
    ['won the run'] = '這一局通關了', ['won the run (ante %d)'] = '通關（底注 %d）', ['lost the run at ante %d'] = '這一局輸在底注 %d',
    ['paused (close the menu to go on)'] = '已暫停（關掉選單就繼續）', ['the only move'] = '只有這一步', ['search'] = '搜尋',
    ['last-hand guard'] = '最後一手保底', ['%d%% sure'] = '把握 %d%%',
    ['stopped: %s'] = '停下了：%s', ['the bot does not answer'] = '程式沒有回應', ['the bot did not start (see the folder logs in Antesight)'] = '程式沒有啟動起來（看 Antesight 資料夾裡的 logs）',
    ['the program ended with an error (see the folder logs in Antesight)'] = '程式出錯退出了（看 Antesight 資料夾裡的 logs）',
    ['The program is missing. Get the full package (Antesight-...-windows.zip), not the source code, from'] = '缺少執行程式。請下載完整安裝包 Antesight-…-windows.zip，不要下載原始碼：',
    ['Another program uses the port that Antesight needs (12346)'] = 'Antesight 要用的連接埠 12346 被別的程式佔用了',
    ['Made for Balatro %s. This is %s: it may stop or give wrong advice'] = '只支援遊戲版本 %s，現在是 %s：可能會停下或給錯建議',
    ['little memory: %d of %d search processes, so it is slow'] = '記憶體不足，搜尋行程只開了 %d/%d 個，會比較慢；記憶體空出來後會自動增加',
    ['the new search setting starts after this step'] = '新的搜尋檔位在這一步算完後生效',
    ['no memory for the chosen search: a smaller one goes on'] = '記憶體不足，開不了選的搜尋，先用小一檔的',
    ['the simulator cannot play this run'] = '模擬器打不了這一局（有別的模組的牌或規則，或是挑戰）', ['the simulator misread the game'] = '模擬器讀錯了局面',
    ['the game did not do what the simulator expected'] = '遊戲的結果和模擬器推算的不一樣', ['too many decisions'] = '這一局太長了',
    ['the policy has no legal action'] = '沒有能做的動作', ['the game did not show the win'] = '遊戲沒有顯示通關畫面',
    ['the game refused the bot\'s action'] = '遊戲沒有接受這一步', ['the game did not finish the bot\'s action'] = '遊戲沒有做完這一步',
    ['Search'] = '搜尋', ['No search'] = '不搜尋',
    ['Deep search could not start. Using Search.'] = '深度搜尋啟動失敗，已切到「搜尋」',
    ['Deep search ran out of memory. Using No search.'] = '深度搜尋中途記憶體不足，已切到「不搜尋」',
    ['Low memory before deep search. Using Search.'] = '記憶體不足，深度搜尋未啟動，已切到「搜尋」',
    ['Search mode'] = '檔位',
    ['Experimental deep search'] = '實驗性深度搜尋',
    ['Light search'] = '輕度搜尋',
    ['Deep is experimental. Not recommended for everyday play.'] = '深度搜尋為實驗性功能，不建議日常使用。',
    ['Full advice: at every step, and you play'] = '完整建議：每一步都提示，由你自己打',
    ['Outside blinds: the same, but not while you play hands'] = '局外建議：商店、擴充包、選盲注等照樣提示，打牌時不提示',
    ['Auto-play: the run counts (Mods > Antesight > Config)'] = '自動打牌：這一局算數（Mods > Antesight > Config）',
    ['Auto-play: from there the run does not count (Mods > Antesight > Config)'] = '自動打牌：從那時起這一局不算數（Mods > Antesight > Config）',
    ['The run no longer counts'] = '這一局已經不算數了', ['   (this run does not count)'] = '   （這一局不算數）',
    ['Game %d of %d'] = '第 %d 局，共 %d 局', ['Game %d'] = '第 %d 局', ['won in a row: %d'] = '已連勝 %d 局', ['seed %s'] = '種子 %s',
    ['replayed from its seed'] = '按種子重放',
  },
}
-- `text` in the language of the game; one with numbers in it by its pattern ('won the run (ante 8)' by 'won the run (ante %d)').
function A.own(text)
  local t = OWN[G.SETTINGS and G.SETTINGS.language or '']
  if not t then return text end
  if t[text] then return t[text] end
  local why = text:match('^stopped: (.*)$')
  if why then return t['stopped: %s']:format(A.own(why)) end
  local n = {}
  local pattern = text:gsub('%%', '%%%%'):gsub('%d+', function(d) n[#n + 1] = tonumber(d) return '%d' end)
  return #n > 0 and t[pattern] and t[pattern]:format(unpack(n)) or text
end
local own = A.own

-- The game's own word `key` where it is not played in English, else `text`.
local function word(key, text)
  if english() then return text end
  local ok, w = pcall(localize, key)
  return ok and type(w) == 'string' and w ~= 'ERROR' and w or text
end

local function named(set, key)
  local ok, n = pcall(localize, {type = 'name_text', set = set, key = key})
  return ok and type(n) == 'string' and n ~= 'ERROR' and n or nil
end

local function rank(c)
  if c.facing == 'back' then return '?' end
  if c.ability.effect == 'Stone Card' then return named('Enhanced', 'm_stone') or 'Stone Card' end
  local ok, r = pcall(localize, c.base.value, 'ranks')
  return ok and type(r) == 'string' and r ~= 'ERROR' and r or tostring(c.base.value)
end

function A.card_name(c)
  if not c then return '?' end
  if c.facing == 'back' then return own('face-down card') end
  if c.ability.set == 'Default' or c.ability.set == 'Enhanced' then
    if english() then return c.base.value .. ' of ' .. c.base.suit end
    return localize(c.base.suit, 'suits_plural') .. rank(c)
  end
  local key = c.config.center.key
  if c.ability.set == 'Booster' then return named('Other', (key:gsub('_%d+$', ''))) or c.ability.name end
  return named(c.ability.set, key) or c.ability.name
end

-- The poker hand of `cards`; how many they are if one lies face down.
local function hand_name(cards)
  for _, c in ipairs(cards) do
    if c.facing == 'back' then return own('%d cards'):format(#cards) end
  end
  local ok, _, name = pcall(G.FUNCS.get_poker_hand_info, cards)
  return ok and type(name) == 'string' and name ~= 'NULL' and name or own('%d cards'):format(#cards)
end

-- The words for action `k` on `card` (a joker, a shop card, ...) and the hand cards `cards`.
function A.words(k, card, cards)
  if k == 'select_blind' then
    local key = G.GAME.round_resets.blind_choices[G.GAME.blind_on_deck]
    return word('b_select', 'Play') .. ' ' .. (named('Blind', key) or G.P_BLINDS[key] and G.P_BLINDS[key].name or 'blind')
  elseif k == 'skip_blind' then return word('b_skip_blind', 'Skip blind')
  elseif k == 'reroll_boss' then return word('b_reroll_boss', 'Reroll boss')
  elseif k == 'play' then return word('b_play_hand', 'Play') .. ' ' .. hand_name(cards)
  elseif k == 'discard' then return word('b_discard', 'Discard') .. ' ' .. #cards
  elseif k == 'use' then return word('b_use', 'Use') .. ' ' .. A.card_name(card)
  elseif k == 'sell_joker' or k == 'sell_consumable' then return word('b_sell', 'Sell') .. ' ' .. A.card_name(card)
  elseif k == 'buy' then return word('b_buy', 'Buy') .. ' ' .. A.card_name(card)
  elseif k == 'buy_and_use' then return word('b_buy', 'Buy') .. word('b_and_use', ' and use') .. ' ' .. A.card_name(card)
  elseif k == 'redeem' then return word('b_redeem', 'Redeem') .. ' ' .. A.card_name(card)
  elseif k == 'open' then return word('b_open', 'Open') .. ' ' .. A.card_name(card)
  elseif k == 'reroll' then return word('k_reroll', 'Reroll shop')
  elseif k == 'end_shop' then return own('Leave shop')
  elseif k == 'cash_out' then return word('b_cash_out', 'Cash out')
  elseif k == 'pick' then return word('b_select', 'Take') .. ' ' .. A.card_name(card)
  elseif k == 'skip_pack' then return word('b_skip', 'Skip pack')
  elseif k == 'move_joker' or k == 'order_jokers' then return own('Reorder jokers')
  end
  return own('Reorder hand')
end

-- The state's key ------------------------------------------------------------

-- An action or a deal is under way. A blocking event alone is no sign of it:
-- selecting a card queues one (the hand's name and level).
local function busy()
  if G.STATE == G.STATES.GAME_OVER then return false end -- its screen never comes to rest
  if not AZB.stable_state() or (G.GAME.STOP_USE or 0) > 0 then return true end
  for k, v in pairs(G.CONTROLLER.locks) do
    if v and k ~= 'frame' and k ~= 'frame_set' then return true end -- those two: a menu opens or closes
  end
  return false
end

local buf, held = {}, {}
local function put(area, n)
  buf[n + 1] = '|'
  n = n + 1
  for _, c in ipairs(area and area.cards or {}) do
    n = n + 1
    buf[n] = c.facing == 'back' and -(c.sort_id or 0) or c.sort_id or 0
  end
  return n
end

-- What tells the run's states apart while advice is on, nil while the game
-- is at work. The hand counts as a set: its order is the player's.
function A.key()
  local B, g = AZB.bot, G.GAME
  if not (B.advising and B.run) or busy() then return nil end
  local r, rr = g.current_round, g.round_resets
  local n = 0
  local function add(v) n = n + 1; buf[n] = v == nil and '-' or tostring(v) end
  add(B.run.id) add(B.outside) add(B.search() == 'none') add(A.epoch) add(G.STATE) add(g.dollars) add(g.chips) add(r.hands_left) add(r.discards_left)
  add(rr.ante) add(g.round) add(g.blind_on_deck) add(rr.blind_choices and rr.blind_choices.Boss) add(g.tags and #g.tags)
  add(r.reroll_cost)
  n = put(G.jokers, n) n = put(G.consumeables, n) n = put(G.pack_cards, n)
  n = put(G.shop_jokers, n) n = put(G.shop_vouchers, n) n = put(G.shop_booster, n)
  local h = 0
  for _, c in ipairs(G.hand and G.hand.cards or {}) do
    h = h + 1
    held[h] = c.facing == 'back' and -(c.sort_id or 0) or c.sort_id or 0
  end
  for i = h + 1, #held do held[i] = nil end
  table.sort(held)
  buf[n + 1] = '|'
  for i = 1, h do buf[n + 1 + i] = held[i] end
  return table.concat(buf, ' ', 1, n + 1 + h)
end

-- The key if the game can be read now: nothing is queued that could still change it.
function A.settled_key()
  if G.STATE ~= G.STATES.GAME_OVER and (AZB.quiet < AZB.config.quiet_frames or not AZB.quiet_now()) then return nil end
  return A.key()
end

-- A number of its own for every card. The game numbers cards from a counter
-- it does not save (G.sort_id), so a run continued after a restart gives new
-- cards the numbers of cards it already has, and the simulator tells cards
-- apart by number: the newer of two cards with one number gets a new one
-- (bot.lua writes them into the cards when the bot plays; advice only into
-- the dump). Returns [card] = number and where the counter would stand.
function A.numbers()
  local seen, out, top = {}, {}, G.sort_id or 0
  for _, c in ipairs(G.I.CARD) do top = math.max(top, c.sort_id or 0) end
  for _, c in ipairs(G.I.CARD) do -- oldest first
    local n = c.sort_id
    if n and seen[n] then
      top = top + 1
      n = top
    end
    if n then seen[n], out[c] = true, n end
  end
  return out, top
end

-- What a dump says beyond the game's own state while advice is on (state.lua):
-- the cards' numbers, the counter, and the entries of its `az` part.
function A.for_dump()
  if not (AZB.bot and AZB.bot.advising) then return nil end
  local top
  A.number, top = A.numbers()
  A.card = {}
  for c, n in pairs(A.number) do A.card[n] = c end
  return {number = A.number, sort_id = top, key = A.settled_key(), played = A.played}
end

-- The hand cards as the player plays them, from the left: the agent works out
-- from them what the last hand scored, which it sees when it plays itself.
local play_highlighted = G.FUNCS.play_cards_from_highlighted
if play_highlighted then
  G.FUNCS.play_cards_from_highlighted = function(...)
    if AZB.bot.advising and G.hand and not (G.play and G.play.cards[1]) then
      local cards = {unpack(G.hand.highlighted)}
      table.sort(cards, function(a, b) return a.T.x < b.T.x end)
      A.played = {__array = true}
      for i, c in ipairs(cards) do A.played[i] = A.number[c] or c.sort_id end
    end
    return play_highlighted(...)
  end
end

-- What is shown ----------------------------------------------------------------

function A.clear()
  if A.now then A.now, A.marks = nil, {} end
end

function A.reset()
  A.clear()
  A.marks, A.old, A.fade, A.ahead, A.shown = {}, {}, nil, nil, nil
  A.epoch, A.working, A.waiting, A.told, A.played, A.card, A.number = 0, false, nil, false, nil, {}, {}
end

local COLOUR = {play = 'BLUE', discard = 'RED', sell_joker = 'GREEN', sell_consumable = 'GREEN', order_jokers = 'PURPLE'}
local LABEL = {
  use = {'b_use', 'USE'}, buy = {'b_buy', 'BUY'}, redeem = {'b_redeem', 'REDEEM'}, open = {'b_open', 'OPEN'},
  pick = {'b_select', 'TAKE'}, sell_joker = {'b_sell', 'SELL'}, sell_consumable = {'b_sell', 'SELL'},
}

-- The marks of the action `a`: a frame around every card it means, the action's
-- name over a joker, a consumable or a shop card, and the places over cards
-- whose order counts.
local function mark(a)
  local marks, colour = {}, G.C[COLOUR[a.type] or 'GOLD']
  local c, label = A.card[a.card], LABEL[a.type]
  if c then
    marks[c] = {colour = colour, text = a.type == 'buy_and_use' and word('b_buy', 'BUY') .. word('b_and_use', ' & USE')
                                        or label and word(label[1], label[2]) or nil}
  end
  for i, n in ipairs(a.cards or {}) do
    if A.card[n] then marks[A.card[n]] = {colour = colour, text = (a.ordered or a.type == 'order_jokers') and tostring(i) or nil} end
  end
  return marks
end

local function sentence(k, card, cards)
  local s = A.words(k, card, cards)
  if k ~= 'order_jokers' and #cards > 0 then
    local ranks = {}
    for i, c in ipairs(cards) do ranks[i] = rank(c) end
    s = s .. ' (' .. table.concat(ranks, ' ') .. ')'
  end
  return s
end

local function phrase(a)
  local cards = {}
  for i, n in ipairs(a.cards or {}) do cards[i] = A.card[n] end
  return sentence(a.type, A.card[a.card], cards)
end

local function percent(p) return p and ('%d%%'):format(math.floor(100 * p + 0.5)) or nil end

-- Shows the agent's advice (az_advice's parameters) if it is for the state the game is in.
function A.show(args)
  if not AZB.bot.advises(args.run) or A.key() ~= args.key then return false end
  local now = {key = args.key, more = args.more, say = args.say}
  if not args.say then
    now.best = phrase(args.best)
    if args.best.ordered then now.best = now.best .. ' ' .. own('in this order') end
    local notes = {}
    if args.by == 'only' then notes[1] = own('only move') else notes[1] = percent(args.best.p) end
    if args.by == 'search' and args.odds then
      notes[#notes + 1] = own('search: beats the blind in %d%% of tries'):format(math.floor(100 * args.odds + 0.5))
    elseif args.by == 'money' then
      notes[#notes + 1] = own('clears just as surely and leaves $%s more'):format(math.max(1, math.floor(args.money + 0.5)))
    elseif args.by == 'guard' then
      notes[#notes + 1] = args.odds and args.odds < 1 and own('last hand: clears the blind %d%% of the time'):format(math.floor(100 * args.odds + 0.5))
                          or own('last hand: this clears the blind')
    end
    if args.more then notes[#notes + 1] = own('searching...') end
    now.note = table.concat(notes, '   ')
    local others = {}
    for i, a in ipairs(args.others or {}) do others[i] = phrase(a) .. ' ' .. (percent(a.p) or '') end
    now.others = #others > 0 and own('or: ') .. table.concat(others, '   ') or nil
  end
  A.now, A.marks = now, args.best and mark(args.best) or {}
  return true
end

-- The agent's own choice before it is made --------------------------------------

-- What the action `a` of the agent's own turn is about, which names its cards by place (act.lua): the joker,
-- consumable or shop card, and the hand cards.
local AREAS = {use = 'consumeables', sell_consumable = 'consumeables', sell_joker = 'jokers', buy = 'shop_jokers',
               buy_and_use = 'shop_jokers', redeem = 'shop_vouchers', open = 'shop_booster', pick = 'pack_cards',
               move_joker = 'jokers', move_hand = 'hand'}
function A.places(a)
  local area = AREAS[a.type] and G[AREAS[a.type]]
  local cards = {}
  for i, at in ipairs(a.cards or {}) do cards[i] = G.hand.cards[at] end
  return area and area.cards[a.index or a.from], cards
end

-- The same by the cards' own numbers, whatever their places: one choice is another if it is about other cards.
function A.meant(a)
  local card, cards = A.places(a)
  local n = {}
  for i, c in ipairs(cards) do n[i] = c.sort_id or 0 end
  table.sort(n)
  return a.type .. ' ' .. tostring(card and card.sort_id) .. ' ' .. table.concat(n, ' ')
end

function A.told_by(a)
  local card, cards = A.places(a)
  return own('choice: ') .. sentence(a.type, card, cards)
end

-- The buttons that a player would press: the game's name for one (or for what it does) and the box it is in.
local BUTTONS = {
  select_blind = {'select_blind', 'blind_select'}, skip_blind = {'skip_blind', 'blind_select'},
  reroll_boss = {'reroll_boss', 'blind_prompt_box'}, reroll = {'reroll_shop', 'shop'}, end_shop = {'toggle_shop', 'shop'},
  cash_out = {'cash_out', 'round_eval'}, skip_pack = {'skip_booster', 'booster_pack'},
  play = {'play_button', 'buttons'}, discard = {'discard_button', 'buttons'},
}
local function button(node, name)
  if not node then return nil end
  if node.config and (node.config.button == name or node.config.id == name) then return node end
  for _, v in pairs(node.children or {}) do
    local inside = v.config and v.config.object
    local b = button(v, name) or type(inside) == 'table' and button(rawget(inside, 'UIRoot'), name)
    if b then return b end
  end
end

local function press_of(k)
  local b = BUTTONS[k]
  if not b then return nil end
  local e = G[b[2]] and button(G[b[2]].UIRoot, b[1])
  if e then return e end
  for _, box in pairs(G.I.UIBOX) do -- (one that floats over the box it belongs to, as Cash Out does)
    e = button(box.UIRoot, b[1])
    if e then return e end
  end
end

-- Marks what `a` is about, as advice does, and the button it presses.
function A.point(a)
  local marks, colour = {}, G.C[COLOUR[a.type] or 'GOLD']
  local card, cards = A.places(a)
  local label = LABEL[a.type]
  if card then
    marks[card] = {colour = colour, text = a.type == 'buy_and_use' and word('b_buy', 'BUY') .. word('b_and_use', ' & USE')
                                           or label and word(label[1], label[2]) or nil}
  end
  for _, c in ipairs(cards) do marks[c] = {colour = colour} end
  local e = press_of(a.type)
  if e then marks[e] = {colour = G.C.WHITE} end
  A.marks = marks
end

-- The choice has been made: its marks go in a moment (they are on the cards as these begin to move). `ahead`: the choice
-- that comes next, if the agent knows it (a recorded run): {type, card, cards}, the cards by number.
function A.pointed(delay, ahead)
  A.old, A.fade = A.marks, love.timer.getTime() + delay
  A.marks, A.shown, A.ahead = {}, nil, ahead
end

-- The choice that comes next by places, as soon as all it is about lies where it is taken from; until then nil.
local function at_place(area, number)
  for i, c in ipairs(area and area.cards or {}) do
    if c.sort_id == number then return i end
  end
end

local WHEN = {play = 'hand', discard = 'hand', select_blind = 'blind', skip_blind = 'blind', reroll_boss = 'blind',
              buy = 'shop', buy_and_use = 'shop', redeem = 'shop', open = 'shop', reroll = 'shop', end_shop = 'shop',
              cash_out = 'eval', pick = 'pack', skip_pack = 'pack'}
function A.lies(a)
  local when, S, s = WHEN[a.type], G.STATES, G.STATE
  if not when and (not AZB.stable_state() or (G.GAME.STOP_USE or 0) > 0) -- (a joker to sell lies there all the time: not while a hand is scored)
      or when == 'hand' and s ~= S.SELECTING_HAND and s ~= S.DRAW_TO_HAND or when == 'blind' and s ~= S.BLIND_SELECT
      or when == 'shop' and s ~= S.SHOP or when == 'eval' and s ~= S.ROUND_EVAL or when == 'pack' and not AZB.is_pack_state() then
    return nil
  end
  local out = {type = a.type}
  if a.card then
    out.index = at_place(G[AREAS[a.type]], a.card)
    if not out.index then return nil end
  elseif BUTTONS[a.type] and when ~= 'hand' and not press_of(a.type) then return nil end
  if a.cards then
    out.cards = {}
    for i, n in ipairs(a.cards) do
      out.cards[i] = at_place(G.hand, n)
      if not out.cards[i] then return nil end
    end
  end
  return out
end

-- Every frame of such a run: old marks go, and the next choice is marked once it can be (returned then, by places).
function A.look_ahead()
  local t = love.timer.getTime()
  if A.fade and t >= A.fade then A.old, A.fade = {}, nil end
  local a = A.ahead and A.lies(A.ahead)
  if not a then return nil end
  A.ahead = nil
  A.point(a)
  A.shown, A.since = A.meant(a), t
  return a
end

-- Every frame, after the game's update and before it is drawn.
function A.tick()
  local working = busy()
  if working and not A.working then A.epoch = A.epoch + 1 end
  A.working = working
  if A.now and A.now.key ~= A.key() then A.clear() end
end

-- The strip's rows: each a list of {text, colour name}. `status`: what the agent is doing until its first advice.
function A.rows(status)
  local n, t = A.now, love.timer.getTime()
  if n then
    A.waiting, A.told = nil, true
    if n.say then return {{{own(n.say), 'TEXT_LIGHT'}}} end
    local rows = {{{n.best, 'TEXT_LIGHT'}, {'   ' .. n.note, 'TEXT_INACTIVE'}}}
    if n.others then rows[2] = {{n.others, 'TEXT_INACTIVE'}} end
    return rows
  end
  if AZB.bot.outside and (G.GAME.facing_blind or G.STATE == G.STATES.SELECTING_HAND) then
    return {{{own('no advice while you play hands'), 'TEXT_INACTIVE'}}}
  end
  if not A.told then return {{{own(status or ''), 'TEXT_LIGHT'}}} end
  if A.working or AZB.bot.paused() then A.waiting = nil else A.waiting = A.waiting or t end
  return {{{A.waiting and t - A.waiting > 0.3 and own('thinking...') or '', 'TEXT_LIGHT'}}}
end

-- A frame around a card and a label at its top left, drawn with the card (it
-- turns and moves with it) and over it. Nothing the cursor could meet.
local texts = {}
local function drawable(s)
  local font = G.LANG.font
  local key = tostring(font.FONT) .. s
  if not texts[key] then texts[key] = love.graphics.newText(font.FONT, s) end
  return texts[key], font
end

local function draw_mark(card, m)
  local w, h = card.VT.w * G.TILESIZE, card.VT.h * G.TILESIZE
  local c, glow = m.colour, 0.75 + 0.25 * math.sin(4 * G.TIMERS.REAL)
  prep_draw(card, 1)
  love.graphics.scale(1 / G.TILESIZE)
  love.graphics.setLineWidth(2.6)
  love.graphics.setColor(0, 0, 0, 0.5)
  love.graphics.rectangle('line', -0.6, -0.6, w + 1.2, h + 1.2, 3, 3)
  love.graphics.setLineWidth(1.6)
  love.graphics.setColor(c[1], c[2], c[3], glow)
  love.graphics.rectangle('line', -0.6, -0.6, w + 1.2, h + 1.2, 3, 3)
  if m.text then
    local t, font = drawable(m.text)
    local s = 0.36 * font.FONTSCALE
    local tw, th = t:getWidth() * s * font.squish, t:getHeight() * s * font.TEXT_HEIGHT_SCALE
    local bw, bh = math.max(tw + 4, 9), th + 2
    love.graphics.setColor(c[1], c[2], c[3], 1)
    love.graphics.rectangle('fill', -1.4, -1.4 - bh / 2, bw, bh, 1.5, 1.5)
    love.graphics.setColor(1, 1, 1, 1)
    love.graphics.draw(t, -1.4 + (bw - tw) / 2 + font.TEXT_OFFSET.x * s / 2, -1.4 - bh / 2 + 1 + font.TEXT_OFFSET.y * s, 0, s * font.squish, s)
  end
  love.graphics.pop()
  love.graphics.setColor(1, 1, 1, 1)
end

local card_draw = Card.draw
if card_draw then
  function Card:draw(layer, ...)
    local r = card_draw(self, layer, ...)
    local m = A.marks[self] or A.old[self]
    if m and layer ~= 'shadow' and self.states.visible then draw_mark(self, m) end
    return r
  end
end

local element_draw = UIElement and UIElement.draw_self
if element_draw then
  function UIElement:draw_self(...)
    local r = element_draw(self, ...)
    local m = A.marks[self] or A.old[self]
    if m and self.states.visible then draw_mark(self, m) end
    return r
  end
end

AZB.rpc.register({
  name = 'az_advice',
  description = 'Shows what the agent would do in the state with `key` (az_bot, az_state) of its turn `run` at giving advice; refused (`shown` false) if the game is in another state by now',
  schema = {
    run = {type = 'integer', required = true},
    key = {type = 'string', required = true},
    best = {type = 'table', required = false, description = '{type, card, cards, ordered, p}: cards by number'},
    others = {type = 'table', required = false, description = 'the next likeliest actions, as `best`'},
    more = {type = 'boolean', required = false, description = 'a search goes on and may change it'},
    by = {type = 'string', required = false, description = "'only', 'search', 'guard', 'money': why, if not the network's word alone"},
    money = {type = 'number', required = false, description = 'dollars it leaves more than the play the network chose'},
    odds = {type = 'number', required = false, description = 'how often it beats the blind, as `by` found'},
    say = {type = 'string', required = false, description = 'a text instead of an action'},
  },
  execute = function(args, send)
    if not args.best and not args.say then return send({message = 'nothing to show', name = AZB.rpc.BAD_REQUEST}) end
    send({shown = A.show(args)})
  end,
})
