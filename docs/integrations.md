# QuickBooks and Xero: not implemented here

`src/cokeeper/integrations/` holds an interface and two stubs. Every method raises
`NotImplementedError`. This rebuild has never connected to QuickBooks or Xero.

## How the original follow-on did it

Both platforms use the OAuth 2.0 authorization-code flow. From reading the original code:

| Step | QuickBooks Online | Xero |
|---|---|---|
| Ask for consent | Intuit's `AuthClient`, accounting scope | Hand-built URL, several granular scopes plus `offline_access` |
| Callback | Authorization code and a company ID (`realmId`) | Authorization code only |
| Exchange the code | `AuthClient.get_bearer_token` | POST to Xero's token endpoint with Basic auth |
| Find the company | Already in the callback | Extra call to `/connections` for the tenant ID |
| Default access-token life in the code | 1 hour | 30 minutes |
| Expiry | Refresh token | Refresh token |
| Read data | Transactions, chart of accounts | Bank transactions, chart of accounts |

The original's saved QuickBooks response came from Intuit's sandbox company. Whether either flow
still works is untested.

## What a real version would have to fix

The audit of the original found these problems, so they are requirements for any future connector:

1. **Check `state`.** The callbacks never verified it, which allows cross-site request forgery.
2. **Real user authentication.** A session ID was the only credential, and a debug route listed them.
3. **Secrets in a secret manager,** never in the repo or the logs.
4. **Encrypted token storage per company,** not a dictionary in memory.
5. **One model per company.** The original shared a single global model between users.
6. **No false success.** The original's main update route reported success without writing anything.
   `write_account` must raise unless the platform confirms the change.
