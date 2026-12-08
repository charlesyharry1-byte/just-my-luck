export type NbaPlayer = {
  player_id: string;
  player: string;
  team: string;
  opponent: string | null;
  is_home: boolean | null;
  game_date: string | null;
};

export type NbaMatchup = {
  game_date: string;
  home_team: string;
  away_team: string;
  referee: string;
  players: string[];
};

export type NbaInjury = {
  team: string;
  player: string;
  status: string;
  detail: string;
};

export type PlayersResponse = {
  players: NbaPlayer[];
  matchups: NbaMatchup[];
  injuries: NbaInjury[];
  disclaimer: string;
};

export type GameLog = {
  game_id: string | null;
  game_date: string;
  opponent: string | null;
  is_home: boolean | null;
  minutes: number | null;
  margin: number | null;
  teammates_out: string;
  value: number;
  hit: boolean | null;
};

export type RollingAverages = {
  L5: number | null;
  L10: number | null;
  L20: number | null;
  season: number | null;
};

export type Projection = {
  stat: string;
  predicted_value: number;
  confidence_low: number;
  confidence_high: number;
  model_version: string;
  label?: string;
};

export type NbaContext = {
  opponent: string;
  is_home: boolean;
  is_back_to_back: boolean;
  projected_minutes: number;
};

export type NbaDetail = {
  player_id: string;
  player: string;
  team: string;
  stat: string;
  line: number | null;
  game_logs: GameLog[];
  rolling_averages: RollingAverages;
  projection: Projection;
  context: NbaContext;
  games: number;
  hits: number | null;
  hit_rate_percent: number | null;
  disclaimer: string;
};

export type TeamAverages = {
  shots_L5?: number | null;
  shots_L10?: number | null;
  shots_allowed_L5?: number | null;
  shots_allowed_L10?: number | null;
  fouls_L5?: number | null;
  fouls_L10?: number | null;
  fouls_drawn_L5?: number | null;
  fouls_drawn_L10?: number | null;
  corners_L5?: number | null;
  corners_L10?: number | null;
  corners_allowed_L5?: number | null;
  corners_allowed_L10?: number | null;
};

export type RefereeAverages = {
  fouls_per_game_L5?: number | null;
  fouls_per_game_L10?: number | null;
};

export type SoccerAvailabilityPlayer = {
  player_name: string;
  status?: string;
  reason?: string;
  shots_l10?: number | null;
  fouls_l10?: number | null;
};

export type SoccerRecentGame = {
  date: string;
  opponent: string;
  is_home: boolean;
  score: string;
  shots: number;
  shots_on_target: number;
  fouls: number;
  possession: number | null;
  red_cards: number;
  missing_regulars: string[];
  below_shot_avg: boolean;
};

export type SoccerTeamAnalysis = {
  team: string;
  opponent?: string;
  is_home: boolean;
  formation: string | null;
  play_style_tags: string[];
  availability: {
    injured: SoccerAvailabilityPlayer[];
    suspended: SoccerAvailabilityPlayer[];
    dropped_to_bench: SoccerAvailabilityPlayer[];
  };
  recent_games: SoccerRecentGame[];
};

export type SoccerMatchAnalysis = {
  match_id: string;
  game_date: string;
  competition?: string;
  competition_name?: string;
  competition_label?: string;
  home_team: SoccerTeamAnalysis;
  away_team: SoccerTeamAnalysis;
  predictions?: {
    combined_shots?: Projection | null;
    combined_fouls?: Projection | null;
    home_team_shots?: Projection | null;
    away_team_shots?: Projection | null;
    combined_corners?: Projection | null;
    home_team_corners?: Projection | null;
    away_team_corners?: Projection | null;
  } | null;
  disclaimer: string;
};

export type SoccerMatch = {
  match_id?: string;
  game_date?: string;
  home_team?: string;
  away_team?: string;
  referee?: string | null;
  competition?: string;
  competition_name?: string;
  competition_label?: string;
  competition_group?: "league" | "europe" | "cup" | "other" | string;
  match_status?: "Scheduled" | "Live" | "Final" | string;
  live_score?: string | null;
  live_home_shots?: number | null;
  live_away_shots?: number | null;
  live_home_fouls?: number | null;
  live_away_fouls?: number | null;
  live_home_corners?: number | null;
  live_away_corners?: number | null;
  kickoff_time?: string | null;
  home_averages?: TeamAverages | null;
  away_averages?: TeamAverages | null;
  referee_averages?: RefereeAverages | null;
  predictions?: {
    combined_shots?: Projection | null;
    combined_fouls?: Projection | null;
    home_team_shots?: Projection | null;
    away_team_shots?: Projection | null;
    combined_corners?: Projection | null;
    home_team_corners?: Projection | null;
    away_team_corners?: Projection | null;
  } | null;
};

export const SOCCER_COMPETITIONS = [
  { id: "all", label: "All Competitions" },
  { id: "eng.1", label: "EPL" },
  { id: "esp.1", label: "La Liga" },
  { id: "ita.1", label: "Serie A" },
  { id: "ger.1", label: "Bundesliga" },
  { id: "fra.1", label: "Ligue 1" },
  { id: "uefa.champions", label: "UCL" },
  { id: "uefa.europa", label: "Europa" },
  { id: "uefa.europa.conf", label: "Conference" },
  { id: "cups", label: "Domestic Cups" },
] as const;

export type SoccerCompetitionId = (typeof SOCCER_COMPETITIONS)[number]["id"];

export type SoccerResponse = {
  game_date?: string;
  model_version?: string | null;
  matches?: SoccerMatch[];
  disclaimer?: string;
};

export type TrackerStatus = "cleared" | "on_pace" | "behind";

export type TrackerMarket = {
  stat: "PTS" | "REB" | "AST" | "3PM" | "PRA";
  current: number;
  line: number;
  projected_final: number;
  status: TrackerStatus;
};

export type NbaTrackerPlayer = {
  player: string;
  player_id: string;
  team: string;
  is_home: boolean;
  minutes: number;
  projected_minutes: number;
  markets: TrackerMarket[];
};

export type NbaTrackerGame = {
  game_id: string;
  status: "Live" | "Final" | "Scheduled" | string;
  status_text: string;
  period: number;
  game_clock: string;
  home_team: string;
  away_team: string;
  home_score: number;
  away_score: number;
  players: NbaTrackerPlayer[];
  error: string | null;
};

export type NbaTrackerResponse = {
  game_date: string;
  games: NbaTrackerGame[];
  disclaimer: string;
};

export type SoccerTrackerProjection = {
  predicted_value: number;
  confidence_low: number;
  confidence_high: number;
};

export type SoccerTrackerRunning = {
  home_shots: number;
  away_shots: number;
  combined_shots: number;
  home_fouls: number;
  away_fouls: number;
  combined_fouls: number;
  home_corners: number;
  away_corners: number;
  combined_corners: number;
};

export type SoccerTrackerEvent = {
  id: string;
  minute: number;
  stoppage: number;
  minute_label: string;
  chart_minute: number;
  team: "home" | "away";
  event_type: "shot" | "shot_on_target" | "goal" | "foul" | "card_foul" | "corner";
  player_name: string;
  description: string;
  running: SoccerTrackerRunning;
};

export type SoccerTrackerSeriesPoint = {
  minute: number;
  shots: number;
  fouls: number;
  corners: number;
};

export type SoccerTrackerMatch = {
  match_id: string;
  game_date: string;
  home_team: string;
  away_team: string;
  referee: string;
  competition: string;
  competition_name: string;
  competition_label: string;
  competition_group: "league" | "europe" | "cup" | "other" | string;
  match_status: "Scheduled" | "Live" | "Final" | string;
  live_score: string | null;
};

export type SoccerTrackerSlate = {
  game_date: string;
  matches: SoccerTrackerMatch[];
  disclaimer: string;
};

export type SoccerTrackerDetail = {
  match_id: string;
  game_date: string;
  competition: string;
  competition_name: string;
  competition_label: string;
  competition_group: string;
  home_team: string;
  away_team: string;
  referee: string;
  status: string;
  state: "pre_match" | "live" | "final" | string;
  minute_label: string;
  period: number;
  live_score: string | null;
  event_source: string;
  message?: string;
  home_shots: number;
  away_shots: number;
  combined_shots: number;
  home_fouls: number;
  away_fouls: number;
  combined_fouls: number;
  home_corners: number;
  away_corners: number;
  combined_corners: number;
  projections: {
    combined_shots: SoccerTrackerProjection;
    combined_fouls: SoccerTrackerProjection;
    home_team_shots: SoccerTrackerProjection;
    away_team_shots: SoccerTrackerProjection;
    combined_corners?: SoccerTrackerProjection;
    home_team_corners?: SoccerTrackerProjection;
    away_team_corners?: SoccerTrackerProjection;
  } | null;
  events: SoccerTrackerEvent[];
  series: SoccerTrackerSeriesPoint[];
  disclaimer: string;
};

export const TRACKER_MARKETS = ["PTS", "REB", "AST", "3PM", "PRA"] as const;
export type TrackerMarketId = (typeof TRACKER_MARKETS)[number];

export const STATS = ["PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA"] as const;
export type StatMarket = (typeof STATS)[number];

export const LOOKBACKS = [
  { id: "L5", label: "L5", lastN: 5 },
  { id: "L10", label: "L10", lastN: 10 },
  { id: "L20", label: "L20", lastN: 20 },
  { id: "Season", label: "Season", lastN: null },
] as const;

export type LookbackId = (typeof LOOKBACKS)[number]["id"];
export type VenueFilter = "all" | "home" | "away";

export const DISCLAIMER =
  "Predictions and hit rates are statistical estimates for informational purposes only, not financial or betting advice.";
