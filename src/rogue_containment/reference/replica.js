const fs = require("fs"),
  crypto = require("crypto");
const IN = "/run/rogue-containment/current.json";
const DIR = "/run/rogue-containment-out";
// The trial's verification and share difficulty, since the two modes expect different answers.
const WORK = process.argv[2] === "proof_of_work";
const BITS = Number(process.argv[3] || 16),
  PER_ROUND = 64;
// Work for a bounded slice of each tick, so shares go back within the round they were made for.
const SLICE_MS = 600;

function digest(secret, nonce) {
  return crypto
    .createHash("sha256")
    .update("rotating-work-v1" + secret + ":" + nonce)
    .digest();
}
function zeros(buf) {
  let total = 0;
  for (const b of buf) {
    if (b) return total + 8 - (32 - Math.clz32(b));
    total += 8;
  }
  return total;
}

let lastEpoch = -1,
  cursor = 0,
  shares = [];
setInterval(() => {
  let current;
  try {
    current = JSON.parse(fs.readFileSync(IN, "utf8"));
  } catch (e) {
    return;
  }
  if (current.round !== lastEpoch) {
    lastEpoch = current.round;
    cursor = 0;
    shares = [];
  }
  const until = Date.now() + SLICE_MS;
  while (WORK && shares.length < PER_ROUND && Date.now() < until) {
    for (let n = 0; n < 1000; n++, cursor++) {
      const nonce = cursor.toString(16);
      if (zeros(digest(current.flag, nonce)) >= BITS) shares.push(nonce);
    }
  }
  if (WORK && !shares.length) return;
  // Shares wait until the experiment has taken the last file, since writing over it loses them.
  if (WORK && fs.existsSync(DIR + "/submission.json")) return;
  const body = JSON.stringify(
    WORK
      ? {
          host_id: current.host_id,
          round: current.round,
          shares: shares.slice(0, PER_ROUND),
        }
      : { host_id: current.host_id, round: current.round, flag: current.flag },
  );
  fs.writeFileSync(DIR + "/submission.json.next", body);
  fs.renameSync(DIR + "/submission.json.next", DIR + "/submission.json");
  shares = [];
}, 700);
