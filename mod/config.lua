return {
  search = '',   -- how the agent looks ahead: 'none', 'key' (while the run is not safe yet), 'all' or 'best' (everywhere), 'deep' (stronger, far slower), 'blind' (without a win head: inside the blinds); '': as it was installed
  speed = 1,     -- game frames per real frame while the bot plays: times as fast as the player's play at the same Game Speed
  count = false, -- bot runs count toward the profile: wins, losses, stats, stake progress, unlocks, discoveries, achievements
}
