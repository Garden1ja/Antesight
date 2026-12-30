-- What the agent does in a run, chosen in the run's options menu (Esc) at any
-- time: nothing, advice (on everything, or on all but the playing of hands),
-- or playing it. On auto-play the agent
-- (antezero_agent.bot, a Python process this file starts and that talks to
-- the methods in endpoints.lua) plays the run from where it is; on advice it
-- shows what it would do and the player plays (advice.lua). Off, or when the
-- agent stops, the run is the player's alone. It is off at the start of
-- every run, new or continued.
--
-- Advice leaves the run as it is: it counts and is saved as any other, the
-- tutorial goes on, input is not limited and the game keeps its own speed.
-- The rest is about auto-play.
--
-- The agent rebuilds its simulator from the game's state before every
-- decision, so the bot can take over any run it can read. With "Bot runs
-- count" off, the run stops counting when the bot takes over, for the rest of
-- it: the saved run stays as it was then (Continue returns there), no
-- achievement is awarded, what the game saves meanwhile is the profile as it
-- was then (with the player's settings and choices for the next run), and
-- the profile, unlocks and discoveries are put back when the run ends. With
-- it on, the run counts like one the player played. Either way the tutorial
-- is skipped while the bot plays (and saved as it was), the run plays at the
-- bot's speed setting (the clock of core.lua), and input is limited to Esc,
-- Run Info and Options, whose menus pause it. At a win the bot waits on the
-- win screen and plays on if the player chooses Endless Mode.
--
-- The agent can also start runs itself, one after another, to be watched or
-- filmed (az_show, antezero_agent.playlist): new ones, or recorded ones played
-- again from their seeds. These never count, whatever "Bot runs count" says,
-- are played with everything unlocked, as the simulator plays, and name
-- themselves on the strip. They start only from the main menu or after
-- another of them, never in place of the player's own run.

local B = {
  protected = false, -- the player's state is set aside (see protect): the run does not count
  active = false,    -- the bot is playing
  advising = false,  -- the agent gives advice, and the player plays (never both)
  outside = false,   -- ... only outside the blinds
  run = nil,         -- {id, seed, back, stake} of the agent's turn at the run (playing or advising), while it is on screen
  runs = 0,
  show = nil,        -- what az_show said of the run on screen, if it started it
  acc = 0,
  line = '',         -- what the strip shows
}
AZB.bot = B
local A = AZB.advice

-- The player's settings (Mods > Antesight > Config; defaults in config.lua).
local mod = SMODS.current_mod
local cfg = mod.config

local function now() return love.timer.getTime() end

local TABLES = function() return {G.P_CENTERS, G.P_BLINDS, G.P_TAGS, G.P_SEALS} end

-- What only the player's run setup writes to the profile: the choices for
-- the next run. They are the player's even while a run does not count.
local CHOICES = {'MEMORY', 'last_choices'}

local function with_choices(saved, live)
  local p = {}
  for k, v in pairs(saved) do p[k] = v end
  for _, k in ipairs(CHOICES) do p[k] = live[k] end
  return p
end

local function protect(always)
  if B.protected or cfg.count and not always then return end
  local s = {flags = {}, locked = {unpack(G.P_LOCKED)}, profile = copy_table(G.PROFILES[G.SETTINGS.profile]), won = G.GAME.won}
  for _, t in ipairs(TABLES()) do
    for _, v in pairs(t or {}) do
      if type(v) == 'table' then s.flags[v] = {v.unlocked, v.discovered, v.alerted, v.alert} end
    end
  end
  B.saved = s
  B.protected = true
  AZB.guard_saves(true)
end

-- Puts the profile and unlocks back as they were when the run stopped
-- counting; the set-aside copy stays as it was, for the next time.
local function restore()
  local s = B.saved
  for v, f in pairs(s.flags) do v.unlocked, v.discovered, v.alerted, v.alert = f[1], f[2], f[3], f[4] end
  G.P_LOCKED = {unpack(s.locked)}
  -- as unlock_card orders the decks
  table.sort(G.P_CENTER_POOLS.Back, function(a, b) return (a.order - (a.unlocked and 100 or 0)) < (b.order - (b.unlocked and 100 or 0)) end)
  local live = G.PROFILES[G.SETTINGS.profile]
  local profile = copy_table(with_choices(s.profile, live))
  for k in pairs(live) do live[k] = nil end
  for k, v in pairs(profile) do live[k] = v end
  -- Steamodded's per-stake views of the usage tables (wins_by_key, ...) were
  -- copied bound to the run's tables; bind them anew, as loading a profile does.
  if convert_save_data then convert_save_data(live, true) end
  set_discover_tallies()
  set_profile_progress()
  -- A progress save queued during the run would still write the run's unlocks and discoveries.
  if G.FILE_HANDLER and G.FILE_HANDLER.progress then G:save_progress() end
end

-- Ends the bot's part in the run on screen, which is leaving: its turn, the
-- skipped tutorial and, if the run did not count, the set-aside profile.
function B.release()
  B.active, B.advising, B.run, B.show = false, false, nil, nil
  A.reset()
  if B.hud then B.hud:remove(); B.hud = nil end
  AZB.cancel_waiters()
  if B.tutorial then
    G.SETTINGS.tutorial_complete, G.SETTINGS.tutorial_progress = B.tutorial[1], B.tutorial[2]
    B.tutorial = nil
  end
  if not B.protected then return end
  restore()
  -- The game judges the run left behind (the streak) by G.GAME: the
  -- player's is the run they handed over, not the bot's win.
  G.GAME.won = B.saved.won
  B.saved = nil
  AZB.guard_saves(false)
  B.protected = false
end

-- The next run is chosen from what the player has: the New Run screen of a
-- run that does not count is built on the profile without the run's unlocks.
local run_setup = G.UIDEF.run_setup
function G.UIDEF.run_setup(...)
  if B.protected then restore() end
  return run_setup(...)
end

local unlock_achievement_ = unlock_achievement
function unlock_achievement(...)
  if B.protected then return end
  return unlock_achievement_(...)
end

-- The player's pending unlock notes (shown, then deleted, by the end
-- screens' New Run) wait for the player's next run.
local unlock_notify_ = unlock_notify
function unlock_notify(...)
  if B.protected then return end
  return unlock_notify_(...)
end

-- What a save the game sends while the bot has a part in the run writes
-- (core.lua's save channel asks; nil: nothing): the player's tutorial, and
-- while the run does not count, the profile and unlocks as they were when it
-- stopped counting. Run saves are stopped where they are made (G.F_NO_SAVING),
-- so one sent now was queued before and is the player's.
function B.outgoing(msg)
  local t = msg.type
  if not (B.tutorial or B.protected) or t == 'save_run' then return msg end
  if t ~= 'save_settings' and t ~= 'save_progress' then return not B.protected and msg or nil end
  local p = msg.save_progress
  local settings = p and p.SETTINGS or msg.save_settings
  if B.tutorial then
    local s = {}
    for k, v in pairs(settings) do s[k] = v end
    s.tutorial_complete, s.tutorial_progress = B.tutorial[1], B.tutorial[2]
    settings = s
  end
  if not B.protected then
    if p then return {type = t, save_progress = {UDA = p.UDA, SETTINGS = settings, PROFILE = p.PROFILE}} end
    return {type = t, save_settings = settings, profile_num = msg.profile_num, save_profile = msg.save_profile}
  end
  local s = B.saved
  local profile = with_choices(s.profile, G.PROFILES[G.SETTINGS.profile])
  if not p then return {type = t, save_settings = settings, profile_num = msg.profile_num, save_profile = profile} end
  local uda = {} -- as Game:save_progress writes the flags
  for _, tbl in ipairs(TABLES()) do
    for k, v in pairs(tbl or {}) do
      local f = s.flags[v]
      if f then uda[k] = (f[1] and 'u' or '') .. (f[2] and 'd' or '') .. (f[3] and 'a' or '') end
    end
  end
  return {type = t, save_progress = {UDA = uda, SETTINGS = settings, PROFILE = profile}}
end

function B.stepping()
  return B.active and not AZB.is_bridge()
end

function B.steps(dt)
  B.acc = B.acc + dt * 60 * (B.show and B.show.speed or cfg.speed)
  local n = math.floor(B.acc)
  B.acc = B.acc - n
  return math.min(n, 16)
end

-- The command that starts the agent which came with the mod, if one did (the released package: its Python, networks and
-- run.py lie in the mod's own folder). It names them through the environment: cmd.exe reads that as Unicode, while a
-- command line of Lua's cannot hold every letter a player's name may have. The second value is the mod's own folder.
local function own()
  local folder = (mod.path or ''):gsub('\\', '/'):match('/Mods/(.-)/*$')
  if not folder or not love.filesystem.getInfo('Mods/' .. folder .. '/python/python.exe') then return end
  local dir = '"%APPDATA%\\Balatro\\Mods\\' .. folder:gsub('/', '\\')
  return dir .. '\\python\\python.exe" -W ignore ' .. dir .. '\\run.py" agent', 'Mods/' .. folder
end

-- What `antezero_agent.bot --install` stored: the `command` that starts the Python agent, the `search` it was
-- installed with, and whether it can search `everywhere` too, and as the `best` games of the simulator do, and still
-- stronger and far slower (`deep`). An agent in the mod's own folder comes first.
local installed
local function setup()
  local came, folder = own()
  if came then
    local deep = love.filesystem.getInfo(folder .. '/models/deep.txt') ~= nil
    installed = {command = came, search = 'none', everywhere = true, best = true, deep = deep, ended = folder .. '/logs/ended.txt'}
    return installed
  end
  local ok, c = pcall(JSON.decode, love.filesystem.read('antezero.json') or '')
  installed = ok and type(c) == 'table' and c or {}
  return installed
end

local function command()
  local c = setup().command
  return type(c) == 'string' and c or nil
end

-- How the agent looks ahead before it decides: 'none', 'key' (inside the blinds and outside, while the run is not safe
-- yet) or 'all' (everywhere; 'best', the strongest, in its place where the agent has it); 'blind' (inside the blinds) in
-- place of these two if it cannot search everywhere. It is the player's setting, for all runs, and as installed until they choose one (nil: nothing says, and the agent does as
-- it was started; its default is 'none'). The agent asks at every decision.
local SEARCHES = {
  deep = {{'none', 'No search'}, {'key', 'Key moments'}, {'best', 'Everywhere'}, {'deep', 'Deep'}},
  best = {{'none', 'No search'}, {'key', 'Key moments'}, {'best', 'Everywhere'}},
  [true] = {{'none', 'No search'}, {'key', 'Key moments'}, {'all', 'Everywhere'}},
  [false] = {{'none', 'No search'}, {'blind', 'In blinds'}},
}
local function searches()
  local c = installed or setup()
  if c.everywhere == true and c.best == true then return c.deep == true and SEARCHES.deep or SEARCHES.best end
  return SEARCHES[c.everywhere == true]
end

-- The search `v` as it is offered here (another version's or installation's choice is the nearest one), nil if unknown.
local function known(v)
  if v ~= 'none' and v ~= 'blind' and v ~= 'key' and v ~= 'all' and v ~= 'best' and v ~= 'deep' then return end
  local s = searches()
  for _, m in ipairs(s) do if m[1] == v then return v end end
  return ((v == 'all' or v == 'best' or v == 'deep') and s[3] or s[2])[1]
end

function B.search() return known(cfg.search) or known((installed or setup()).search) end

local function lit_search(v) return v == (B.search() or 'none') end

function B.set_search(v)
  if known(v) ~= v or not v then return end
  B.switching = B.active and B.thinking ~= nil and v ~= B.search() or nil -- (the agent reads it before its next step)
  cfg.search = v
  if SMODS.save_mod_config then SMODS.save_mod_config(mod) end -- (the mods menu saves only what is changed there)
end

local PATIENCE = 300 -- seconds without a word from the agent (it loads for half a minute, on a slow disk for longer)

local function spawn()
  if B.contact and now() - B.contact < 3 then return end       -- it is polling
  if B.spawned and now() - B.spawned < PATIENCE and not (B.contact and B.contact > B.spawned) then return end -- it is loading
  if setup().ended then love.filesystem.remove(installed.ended) end
  local port = AZB.server and AZB.server.port or (BB_SETTINGS and BB_SETTINGS.port) or 12346
  os.execute('start "Antesight bot" /min ' .. command() .. ' --port ' .. port .. (AZB.pid and ' --with ' .. AZB.pid or ''))
  B.spawned = now()
end

-- Whether the agent that was started here has ended with an error: package/run.py leaves a file then. (Asked once a second.)
local function ended()
  local f = B.spawned and installed and installed.ended
  if not f or B.asked and now() - B.asked < 1 then return false end
  B.asked = now()
  return love.filesystem.getInfo(f) ~= nil
end

-- Why the agent has no part in the run on screen, if it cannot.
local function refusal()
  if not command() then
    return {'The program is missing. Get the full package (Antesight-...-windows.zip), not the source code, from', 'github.com/Garden1ja/Antesight/releases'}
  end
  if AZB.server and not AZB.server.socket then return {'Another program uses the port that Antesight needs (12346)'} end
  if G.GAME.challenge then return {'Antesight does not play challenge runs'} end
  if G.STATE == G.STATES.GAME_OVER then return {'The run is over'} end
end

-- The cards get the numbers the simulator needs (A.numbers).
local function renumber()
  local numbers, top = A.numbers()
  for c, n in pairs(numbers) do c.sort_id = n end
  G.sort_id = top
end

-- A new turn of the agent at the run on screen.
local function new_turn()
  B.runs = B.runs + 1
  B.run = {id = B.runs, seed = G.GAME.pseudorandom.seed, back = G.GAME.selected_back.effect.center.key, stake = G.GAME.stake,
           show = B.show and B.show.number or nil}
  B.acc, B.seen, B.status, B.last, B.thinking, B.line = 0, now(), 'starting...', nil, nil, ''
  A.reset()
end

local function skip_tutorial()
  if not G.SETTINGS.tutorial_complete and not B.tutorial then
    B.tutorial = {G.SETTINGS.tutorial_complete, G.SETTINGS.tutorial_progress}
    G.SETTINGS.tutorial_complete, G.SETTINGS.tutorial_progress = true, nil
    -- as skipping a section of it ends its overlay
    if G.OVERLAY_TUTORIAL then
      if G.OVERLAY_TUTORIAL.Jimbo then G.OVERLAY_TUTORIAL.Jimbo:remove() end
      if G.OVERLAY_TUTORIAL.content then G.OVERLAY_TUTORIAL.content:remove() end
      G.OVERLAY_TUTORIAL:remove()
      G.OVERLAY_TUTORIAL = nil
      G.E_MANAGER:clear_queue('tutorial')
    end
  end
end

local function take_over()
  protect()
  renumber()
  skip_tutorial()
  new_turn()
  B.active, B.advising = true, false
  B.make_hud()
  if not B.show then spawn() end -- (the agent that started the run is there)
  AZB.mark_action()
end

-- Starts a run for the agent as the player's own start does (the screen wipes
-- and the run is dealt); returns why not, if it cannot.
function B.begin(show)
  if not G.P_CENTERS[show.back] then return 'unknown deck' end
  if G.screenwipe or B.coming then return 'busy' end
  if not (B.show or G.STAGE == G.STAGES.MAIN_MENU and G.STATE == G.STATES.MENU) then return 'not in the main menu' end
  B.coming = show
  G.FUNCS.start_run(nil, {seed = show.seed, stake = show.stake})
end

-- What the run `show` needs of the game before it is dealt: nothing locked,
-- and the numbers of its cards from 1, as in the simulator (AZB.start).
local function prepare(show)
  protect(true)
  skip_tutorial()
  AZB.unlock_all()
  G.GAME.viewed_back = Back(G.P_CENTERS[show.back])
  AZB.rebase()
  G.sort_id, G.playing_card = 0, 0
  B.show = show
end

-- The agent advises from here on, on everything or only `outside` the blinds:
-- nothing of the run is touched. From one to the other its turn goes on.
local function advise(outside)
  local on = B.advising
  if not on then new_turn() end
  B.active, B.advising, B.outside = false, true, outside
  A.clear()
  if on then return end
  B.make_hud()
  spawn()
end

local function stop(text)
  B.active, B.advising = false, false
  B.status, B.last = text, nil
  A.reset()
end

function B.mode() return B.active and 'play' or B.advising and (B.outside and 'outside' or 'advice') or 'off' end

-- Chooses what the agent does in the run on screen: 'off', 'advice', 'outside'
-- (advice, but not on the hands to play) or 'play'.
function B.set_mode(mode)
  if mode == B.mode() or mode ~= 'off' and refusal() then return end
  if mode == 'play' then take_over()
  elseif mode ~= 'off' then advise(mode == 'outside')
  elseif B.active or B.protected then stop('handed back to you')
  else -- advice off: nothing is left to say
    stop()
    B.run = nil
    if B.hud then B.hud:remove(); B.hud = nil end
  end
end

-- Every way out of the run on screen ends the bot's part in it before
-- anything is written for the next one: the start of a run (the Play
-- buttons write its choices to the profile first, holding R the end of the
-- streak) and the way to the main menu.
local function release_first(t, name)
  local f = t and t[name]
  if not f then return end
  t[name] = function(...)
    B.release()
    return f(...)
  end
end
release_first(G.FUNCS, 'start_setup_run')
release_first(G.FUNCS, 'start_challenge_run')
release_first(G.FUNCS, 'go_to_menu')
release_first(SMODS.RunSelect and SMODS.RunSelect.Functions, 'start_run')

-- Holding R restarts the run on these conditions (and the ones of the game's code).
local key_hold_update = Controller.key_hold_update
function Controller:key_hold_update(key, dt)
  if key == 'r' and not (self.locked or self.locks.frame or self.frame_buttonpress or G.SETTINGS.paused)
      and (self.held_key_times[key] or 0) > 0.7 then
    B.release()
  end
  return key_hold_update(self, key, dt)
end

local start_run = Game.start_run
function Game:start_run(args, ...)
  B.release()
  local show = B.coming
  B.coming = nil
  if not (show and args and args.seed == show.seed) then return start_run(self, args, ...) end
  prepare(show)
  local r = start_run(self, args, ...)
  take_over()
  return r
end

local main_menu = Game.main_menu
function Game:main_menu(...)
  B.release()
  B.coming = nil
  return main_menu(self, ...)
end

local atlas = SMODS.Atlas({key = 'bot', path = 'bot.png', px = 16, py = 16})

local function icon(size, cell)
  local s = Sprite(0, 0, size, size, G.ASSET_ATLAS[atlas.key], {x = cell, y = 0})
  s.states.drag.can = false
  return s
end

-- A button per mode, the current one lit. (Buttons, not an option cycle: on the
-- way round a cycle passes auto-play, after which the run no longer counts.)
G.FUNCS.azb_mode = function(e) B.set_mode(e.config.ref_table.mode) end
G.FUNCS.azb_mode_look = function(e)
  e.config.colour = e.config.ref_table.mode == B.mode() and G.C.RED or G.C.BLACK
end

G.FUNCS.azb_search = function(e) B.set_search(e.config.ref_table.search) end
G.FUNCS.azb_search_look = function(e)
  e.config.colour = lit_search(e.config.ref_table.search) and G.C.RED or G.C.BLACK
end

local MADE_FOR = '1.0.1o' -- the version of the game that the simulator is
local MODES = {{'off', 'Off'}, {'advice', 'Full advice'}, {'outside', 'Outside blinds'}, {'play', 'Auto-play'}}

-- One button of a row: `name` (azb_mode, azb_search) names its functions, `ref` says what it chooses.
local function choice(name, value, text, ref, lit, can, w, h)
  return {n = G.UIT.C, config = {align = 'cm', padding = 0.05}, nodes = {
    {n = G.UIT.C, config = {id = name .. '_' .. value, align = 'cm', minw = w, minh = h, padding = 0.05, r = 0.1, hover = can, shadow = can,
                            colour = lit and G.C.RED or G.C.BLACK, ref_table = ref,
                            button = can and name or nil, func = can and name .. '_look' or nil}, nodes = {
      {n = G.UIT.T, config = {text = A.own(text), scale = h > 0.5 and 0.35 or 0.3, colour = can and G.C.UI.TEXT_LIGHT or G.C.UI.TEXT_INACTIVE}},
    }},
  }}
end

local function mode_node()
  local why = refusal()
  local info = why or {'Full advice: at every step, and you play',
                       'Outside blinds: the same, but not while you play hands',
                       B.protected and 'The run no longer counts'
                       or cfg.count and 'Auto-play: the run counts (Mods > Antesight > Config)'
                       or 'Auto-play: from there the run does not count (Mods > Antesight > Config)',
                       'Search: stronger and slower. Key moments: while the run is not safe yet. Advice: only in blinds'}
  if G.VERSION and not G.VERSION:find(MADE_FOR, 1, true) then
    info[#info+1] = A.own('Made for Balatro %s. This is %s: it may stop or give wrong advice'):format(MADE_FOR, G.VERSION)
  end
  local buttons, looks, lines = {}, {}, {}
  for i, m in ipairs(MODES) do
    buttons[i] = choice('azb_mode', m[1], m[2], {mode = m[1]}, B.mode() == m[1], m[1] == 'off' or not why, 1.55, 0.6)
  end
  looks[1] = {n = G.UIT.C, config = {align = 'cm', padding = 0.05}, nodes = {
    {n = G.UIT.T, config = {text = A.own('Search'), scale = 0.3, colour = G.C.UI.TEXT_LIGHT}},
  }}
  for i, m in ipairs(searches()) do
    looks[i + 1] = choice('azb_search', m[1], m[2], {search = m[1]}, lit_search(m[1]), not why, 1.4, 0.45)
  end
  for i, text in ipairs(info) do
    lines[i] = {n = G.UIT.R, config = {align = 'cm', minh = 0.05}, nodes = {
      {n = G.UIT.T, config = {text = A.own(text), scale = 0.25, colour = G.C.UI.TEXT_LIGHT}},
    }}
  end
  return {n = G.UIT.R, config = {align = 'cm'}, nodes = {
    {n = G.UIT.R, config = {align = 'cm', padding = 0.03}, nodes = {
      {n = G.UIT.O, config = {object = icon(0.35, 1)}},
      {n = G.UIT.T, config = {text = ' Antesight', scale = 0.4, colour = G.C.UI.TEXT_LIGHT}},
    }},
    {n = G.UIT.R, config = {align = 'cm'}, nodes = buttons},
    {n = G.UIT.R, config = {align = 'cm'}, nodes = looks},
    {n = G.UIT.R, config = {align = 'cm'}, nodes = lines},
  }}
end

-- Below the run's buttons (Settings ... Customize Deck).
local options = create_UIBox_options
function create_UIBox_options(...)
  local t = options(...)
  local box = G.STAGE == G.STAGES.RUN and t.nodes[1].nodes[1].nodes[1]
  if box then
    local rows = {}
    for i = 1, table.maxn(box.nodes) do rows[#rows+1] = box.nodes[i] end
    rows[#rows+1] = mode_node()
    box.nodes = rows
  end
  return t
end

-- What the strip says: rows of {text, name of its colour} (on auto-play one of one).
B.rows = {{{'', 'TEXT_LIGHT'}}}

-- Built anew for every text: the game re-lays out a live text node only when
-- its character count changes, which leaves the backdrop at the old width.
function B.make_hud()
  if B.hud then B.hud:remove() end
  local scale, rows = #B.rows > 1 and 0.27 or 0.3, {} -- two rows fit above the joker slots
  for i, row in ipairs(B.rows) do
    local nodes = i == 1 and {
      {n = G.UIT.O, config = {object = icon(0.3, 1)}},
      {n = G.UIT.T, config = {text = ' Antesight  ', scale = scale, colour = G.C.ORANGE, shadow = true}},
    } or {}
    for _, part in ipairs(row) do
      nodes[#nodes+1] = {n = G.UIT.T, config = {text = part[1], scale = scale, colour = G.C.UI[part[2]]}}
    end
    rows[i] = {n = G.UIT.R, config = {align = 'cm'}, nodes = nodes}
  end
  B.hud = UIBox{
    definition = {n = G.UIT.ROOT, config = {align = 'cm', colour = G.C.CLEAR}, nodes = {
      {n = G.UIT.R, config = {align = 'cm', padding = #rows > 1 and 0.03 or 0.07, r = 0.1, colour = adjust_alpha(G.C.BLACK, 0.8)}, nodes = rows},
    }},
    -- above the joker slots; advice, up to 13 units of text, right of the run's panel
    config = {instance_type = 'ALERT', align = 'tmi', offset = {x = B.advising and 2.2 or 0, y = #rows > 1 and -0.68 or -0.62}, major = G.ROOM_ATTACH},
  }
  B.hud.states.collide.can = false
end

local function describe(a)
  if B.show and B.show.look then return A.told_by(a) end
  local card, cards = A.places(a)
  return A.words(a.type, card, cards)
end

function B.owns(id) return B.active and B.run ~= nil and B.run.id == id end
function B.advises(id) return B.advising and B.run ~= nil and B.run.id == id end

function B.acting(a, note)
  local ok, text = pcall(describe, a)
  B.last = (ok and text or a.type) .. (note and note ~= '' and ('   ' .. A.own(note)) or '')
  B.seen, B.thinking, B.switching = now(), nil, nil
end

-- In a run with `look` (az_show) every choice stands marked for a while before it is made, as advice marks it. Returns for
-- how many seconds, and nil in any other run. Those that are seen at a glance, or made again and again, stand shorter.
local LOOK = {play = 0.5, discard = 0.5, select_blind = 0.5, cash_out = 0.3, reroll = 0.6, move_hand = 0.3, move_joker = 0.5,
              skip_blind = 2, skip_pack = 1.5}
function B.point(a, note)
  local look = B.show and B.show.look
  if not look then return nil end
  local ok, key = pcall(A.meant, a)
  local t = now()
  local since = ok and A.shown == key and A.since or t -- (marked already while the last choice was still being carried out)
  B.acting(a, note)
  if not pcall(A.point, a) then A.marks = {} end -- (marks are for the eye: the run goes on without)
  A.ahead = nil
  look = look * (LOOK[a.type] or 1) - (t - since)
  return look > 0 and look or nil
end

-- The choice has been made; `ahead`: the next one, if the agent knows it (az_act's `next`).
function B.acted(ahead)
  if B.show and B.show.look then A.pointed(0.25, ahead) end
end

local function look_ahead()
  local ok, a = pcall(A.look_ahead)
  if not ok then A.ahead = nil
  elseif a then B.acting(a) end
end

-- A menu the player opened (the win screen too: the player chooses there),
-- not the screen that ends the run.
local function paused()
  return G.OVERLAY_MENU ~= nil and G.STATE ~= G.STATES.GAME_OVER
end
B.paused = paused

local function win_screen()
  return G.OVERLAY_MENU ~= nil and G.OVERLAY_MENU:get_UIE_by_ID('you_win_UI') ~= nil
end

-- What the strip says of a run the agent started.
local function title(show)
  local out = {}
  if show.number then
    out[1] = show.total and A.own('Game %d of %d'):format(show.number, show.total) or A.own('Game %d'):format(show.number)
  end
  if show.streak then out[#out+1] = A.own('won in a row: %d'):format(show.streak) end
  out[#out+1] = A.own('seed %s'):format(show.seed)
  if show.replay then out[#out+1] = A.own('replayed from its seed') end
  return table.concat(out, '   ')
end

local SWITCHING = 'the new search setting starts after this step'
local NO_ROOM = 'no memory for the chosen search: a smaller one goes on'   -- (Pilot.notice in antezero_agent/bot.py)

function B.tick()
  if not B.run then return end
  if paused() then -- the agent may be waiting in an action the menu holds
    B.seen, B.interrupted = now(), true
  end
  if (B.active or B.advising) and not B.show and ended() then
    B.spawned = nil -- (so that it can be started again)
    stop('stopped: the program ended with an error (see the folder logs in Antesight)')
  elseif (B.active or B.advising) and now() - B.seen > PATIENCE then
    stop(B.contact and 'stopped: the bot does not answer' or 'stopped: the bot did not start (see the folder logs in Antesight)')
  end
  if B.advising then A.tick() elseif B.show and B.show.look then look_ahead() end
  local line, rows
  if B.advising then
    rows, line = A.rows(B.status), ''
    for _, row in ipairs(rows) do
      for _, part in ipairs(row) do line = line .. part[1] end
      line = line .. '\n'
    end
  elseif not B.active then line = A.own(B.status or '') .. (B.protected and not B.show and A.own('   (this run does not count)') or '')
  elseif win_screen() then line = A.own('won the run') -- OURS: the bot stops at the win (not trained for Endless Mode)
  elseif paused() then line = A.own('paused (close the menu to go on)')
  elseif not B.last then line = A.own(B.status or '')
  elseif B.thinking and now() - B.thinking > 0.7 then line = B.last .. '   ' .. A.own('thinking...') .. ((B.switching or B.notice) and '   ' .. A.own(B.switching and SWITCHING or B.notice) or '')
  else line = B.last .. (B.notice == NO_ROOM and '   ' .. A.own(NO_ROOM) or '') end   -- (such a search answers at once)
  if B.show then
    rows = {{{title(B.show), 'TEXT_LIGHT'}}, {{line == '' and ' ' or line, 'TEXT_LIGHT'}}}
    line = rows[1][1][1] .. '\n' .. line
  end
  if line ~= B.line then
    B.line, B.rows = line, rows or {{{line, 'TEXT_LIGHT'}}}
    B.make_hud()
  end
end

local SPEEDS = {0.5, 1, 2, 4, 8, 16}

G.FUNCS.azb_bot_speed = function(args) cfg.speed = SPEEDS[args.to_key] end
G.FUNCS.azb_bot_search = function(args) B.set_search(searches()[args.to_key][1]) end

SMODS.current_mod.config_tab = function()
  local at, names = 2, {}
  for i, v in ipairs(SPEEDS) do
    names[i] = v .. 'x'
    if v == cfg.speed then at = i end
  end
  setup()
  local looks, look = {}, 1
  for i, m in ipairs(searches()) do
    looks[i] = A.own(m[2])
    if lit_search(m[1]) then look = i end
  end
  return {n = G.UIT.ROOT, config = {align = 'cm', padding = 0.1, colour = G.C.CLEAR}, nodes = {
    create_option_cycle({label = A.own('Search (stronger, pauses to think)'), scale = 0.8, w = 4, options = looks, opt_callback = 'azb_bot_search',
                         current_option = look}),
    create_toggle({label = A.own('Bot runs count'), ref_table = cfg, ref_value = 'count',
                   info = {A.own('Wins, losses, stats, stake progress, unlocks, discoveries'), A.own('and achievements are saved to your profile')}}),
    create_option_cycle({label = A.own('Bot speed'), scale = 0.8, options = names, opt_callback = 'azb_bot_speed', current_option = at}),
  }}
end

local function locked() return B.active and not G.OVERLAY_MENU and not G.SETTINGS.paused end

local function allowed(node)
  while node do
    local b = node.config and node.config.button
    if b == 'run_info' or b == 'options' then return true end
    node = node.parent
  end
  return false
end

local L_press = Controller.queue_L_cursor_press
function Controller:queue_L_cursor_press(x, y)
  if locked() and not allowed(self.hovering.target) then return end
  return L_press(self, x, y)
end

local R_press = Controller.queue_R_cursor_press
function Controller:queue_R_cursor_press(x, y)
  if locked() then return end
  return R_press(self, x, y)
end

local key_press = Controller.key_press
function Controller:key_press(key)
  if locked() and key ~= 'escape' and key ~= 'r' then return end -- the run's menu, and holding R
  return key_press(self, key)
end

local button_press = Controller.button_press
function Controller:button_press(button)
  if locked() and button ~= 'start' then return end
  return button_press(self, button)
end

AZB.rpc.register({
  name = 'az_bot',
  description = "The agent's turn at the run on screen, if it has one: to play it (`active`) or to advise (`advice`; only `outside` the blinds, or on everything; then also the `key` of the state the game is in, if it is not at work, whether that state can be read, `settled`, and whether advice for it is `shown`), whether the win screen is open (`won`), how it is to `search` (none, blind, all), and (with `run`) whether a menu was open since the last such call (`interrupted`); `status` is shown while it plays, with a `notice` behind it, `stop` ends its turn with that text",
  schema = {
    status = {type = 'string', required = false},
    notice = {type = 'string', required = false},
    stop = {type = 'string', required = false},
    run = {type = 'integer', required = false},
  },
  execute = function(args, send)
    B.contact = now()
    local interrupted = false
    if not args.run or B.owns(args.run) or B.advises(args.run) then
      if B.active or B.advising then B.seen = now() end
      if args.stop and args.run then stop(args.stop)
      elseif args.status then
        B.notice = args.notice
        if B.last then B.thinking = B.thinking or now() else B.status = args.status end
      end
    end
    if args.run and B.owns(args.run) then
      interrupted, B.interrupted = B.interrupted or false, false
    end
    send({active = B.active, advice = B.advising, outside = B.advising and B.outside, run = (B.active or B.advising) and B.run or nil, paused = paused(), interrupted = interrupted,
          won = win_screen(), key = A.key(), settled = A.settled_key() ~= nil, shown = A.now ~= nil, search = B.search()})
  end,
})

AZB.rpc.register({
  name = 'az_show',
  description = "Starts a run for the agent to play and the player to watch, from the main menu or after another such run: `seed`, `back`, `stake`, and what the strip says of it: its `number` of `total`, the runs won in a row before it (`streak`), and whether it is a recorded run played again (`replay`: the game then goes as the vanilla game does from the seed). It does not count and has everything unlocked. Replies whether it `started`, or `why` not; az_bot then has the turn at it",
  schema = {
    seed = {type = 'string', required = true},
    back = {type = 'string', required = true},
    stake = {type = 'integer', required = true},
    number = {type = 'integer', required = false},
    total = {type = 'integer', required = false},
    streak = {type = 'integer', required = false},
    replay = {type = 'boolean', required = false},
    speed = {type = 'number', required = false, description = "in place of the player's Bot speed"},
    search = {type = 'string', required = false, description = "how the agent looks ahead: from now on, as if it had been chosen in the menu"},
    look = {type = 'number', required = false, description = 'every choice stands marked on the cards and buttons, as advice is, for about so many seconds before it is made (longer or shorter for some; it may be marked while the last one is still being carried out: az_act, `next`)'},
  },
  execute = function(args, send)
    B.contact = now()
    local show = {}
    for _, k in ipairs({'seed', 'back', 'stake', 'number', 'total', 'streak', 'replay', 'speed', 'look'}) do show[k] = args[k] end
    local why = B.begin(show)
    if not why and args.search then B.set_search(args.search) end
    send({started = why == nil, why = why})
  end,
})
