# VentureLens: how the tool works

VentureLens turns the two models into something a VC analyst can use without reading any code.
**Live tool:** https://jazzy-zabaione-e1fd2c.netlify.app/

Four models score every startup on its chance of success, and a fifth model estimates how much money a successful
startup tends to raise. The investor chooses the companies, and the page splits the budget between them.
The tool does **not** predict investment returns, because the data has no price history.

## Step 1: Set the budget and the rules

![Step 1](images/venturelens_step1_rules.png)

| Setting | Meaning |
|---|---|
| Total money to invest | The full budget |
| Keep as cash | Part of the budget held back |
| Most in one company / industry / country | Limits that stop money piling up in one place |
| Smallest cheque per company | No company gets less than this |
| Company status, least funding raised so far | Filters for the shortlist |
| What counts as a "success" vote | Each model's own cut-off, chosen during training |
| Models that must agree | How many of the four models must say "success" |
| How many companies to list | Length of the shortlist |

## Step 2: See what the models think

![Step 2](images/venturelens_step2_shortlist.png)

Each percentage is that model's chance of success. A bold value is above that model's own cut-off.
"Agree" shows how many models said yes, and "Likely raise" is the funding estimate. The investor ticks the companies they want.

## Step 3: Split the money

![Step 3](images/venturelens_step3_split.png)

Five methods: Blend of all models, Model-predicted amounts, Diversified, Success-probability weighted, and Equal weight.
The table shows each model's suggestion, the final **Suggested** amount, and a **Your amount** box the investor can edit.

## Where to trust it, and where not

- The success score is a ranking aid (AUC about 0.67), not a promise.
- The funding figure is a rough guide: use the band and range.
- The suggested split is a starting point for discussion. It does not know the team, the deal terms or the fund's strategy.
