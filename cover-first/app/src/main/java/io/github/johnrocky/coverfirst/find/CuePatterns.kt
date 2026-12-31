// Ported to Kotlin from LiquidAI/LFM2.5-Encoder-350M-PII-Detector (LFM Open License v1.0, see licenses/LFM-1.0.txt). Changed: rewritten in Kotlin.
package io.github.johnrocky.coverfirst.find

internal object CuePatterns {
    // Longer expressions take precedence. Equal lengths keep the original cue order.
    val ids = mapOf(
        "identity.passport" to py(
            """(?i)(?:passport(?:\s*(?:no|number|num|nr|#))?|n[°ºo]\.?\s*(?:de\s*)?passaporte|""" +
            """n[°ºo]\.?\s*(?:de\s*)?passeport|n[.°ºo]*\s*(?:de\s*)?pasaporte|reisepass(?:nr|nummer)?|""" +
            """جواز\s*سفر(?:\s*رقم)?|so\s*h[oó]\s*chi[ếe]u|reisepass\s*-?\s*nr|passeport\s*n[°ºo]?|""" +
            """pasaporte\s*n[°ºo]?|رقم\s*جواز\s*السفر|numer\s*paszportu|h[oó]\s*chi[ếe]u|pasul?(?:uri)?|""" +
            """หนังสือเดินทาง|reisedokument|パスポート(?:番号)?|passaporto|диабатирио|διαβατήριο|여권(?:번호)?|paspoort|""" +
            """paszport|पासपोर्ट|pas\s*nr|uütlevee|паспорт|护照号?|pase)"""
        ),
        "identity.tax_id" to py(
            """(?i)(?:vat\s*(?:id|no|number|reg|registration|#)?|tax\s*(?:id|identification|no|number|#)?|""" +
            """num[ée]ro\s*(?:fiscal|de\s*tva)|mok[ėe]t[oų]jo\s*kodas|identifiant\s*fiscal|daňov[eé]\s*č[ií]slo|""" +
            """adoazonos[ií]t[oó]|momsregistrerings|расчётный\s*номер|steuer\s*-?\s*id|steuer\s*-?\s*nr|""" +
            """codice\s*fiscale|ust\s*-?\s*idnr|partita\s*iva|btw\s*-?\s*nr|ad[oó]sz[aá]m|steuernummer|""" +
            """umsatzsteuer|رقم\s*ضريبي|ičo\s*dph|\bCNPJ\b|\bTIN\b|\bEIN\b|\bVAT\b|\bNIF\b|\bCIF\b|\bCPF\b|\bRFC\b|""" +
            """\bNIP\b|\bPAN\b|\bΑΦΜ\b|\bDPH\b|사업자등록번호|momsnr|纳税人识别号|マイナンバー|पैन|αφμ|ИНН|инн|pvm|税号|税務|세금)"""
        ),
        "identity.national_id" to py(
            """(?i)(?:national\s*(?:id|identity|insurance)\s*(?:no|number|#)?|szem[eé]lyi\s*(?:azonos[ií]t[oó]|""" +
            """igazolv[aá]ny)|num[ée]ro\s*de\s*s[ée]curit[ée]\s*sociale|n[°ºo]\.?\s*(?:de\s*)?s[ée]curit[ée]|""" +
            """personalausweis(?:nr|nummer)?|nomor\s*induk\s*kependudukan|documento\s*de\s*identidad|""" +
            """आधार(?:\s*संख्या|\s*नंबर)?|αριθμ[όο]ς\s*ταυτ[όο]τητας|carta\s*d['’]?identit[aà]|""" +
            """s[ée]curit[ée]\s*sociale|cod\s*numeric\s*personal|identit[ée]\s*nationale|\brodn[eé]\s*č[ií]slo\b|""" +
            """num[ée]ro\s*national|documento\s*nacional|codice\s*identit[aà]|burgerservicenummer|""" +
            """ausweis\s*-?\s*nr|carte\s*nationale|henkil[öo]tunnus|номер\s*паспорта|personas\s*kods|""" +
            """asmens\s*kodas|الرقم\s*الوطني|cpr\s*-?\s*nr|can\s*cu[oơ]c|personnummer|身份证(?:号|号码)?|рациональный|""" +
            """주민(?:등록)?번호|บัตรประชาชน|身份證(?:字號)?|رقم\s*وطني|c[ée]dula|\bPESEL\b|isikukood|so\s*cmnd|\bNINO\b|""" +
            """\bNRIC\b|\bNIN\b|\bDNI\b|\bNIE\b|\bNIF\b|\bBSN\b|\bCPR\b|เลขบัตร|\bKTP\b|\bNIK\b|マイナンバー|insee|cmnd|""" +
            """cccd|ΑΔΤ|cnp)"""
        ),
        "identity.drivers_license" to py(
            """(?i)(?:driver'?s?\s*licen[cs]e\s*(?:no|number|#)?|gi[aâ]y\s*ph[eé]p\s*l[aá]i\s*xe|""" +
            """f[üu]hrerschein(?:nr|nummer)?|patente\s*(?:di\s*guida|nr)?|водительское\s*удостоверение|""" +
            """licencia\s*de\s*conducir|vezet[őo]i\s*enged[eé]ly|permiso\s*de\s*conducir|permis\s*de\s*conducere|""" +
            """permis\s*de\s*conduire|carnet\s*de\s*conducir|driving\s*licen[cs]e|رخصة\s*(?:ال)?قيادة|""" +
            """permis\s*conduire|b[aă]ng\s*l[aá]i|рукавительское|prawo\s*jazdy|f[øo]rerbevis|\bDL\b\s*#?|""" +
            """k[øo]rekort|k[öo]rkort|운전면허(?:증)?|rijbewijs|ajokortti|ใบขับขี่|运转驾驶证|運転免許|驾驶证|免許)"""
        ),
        "healthcare.medical_record" to py(
            """(?i)(?:n[°ºo]\.?\s*(?:de\s*)?dossier(?:\s*m[ée]dical)?|n[ºo]\.?\s*(?:de\s*)?historia\s*cl[ií]nica|""" +
            """medical\s*record\s*(?:no|number|#)?|patient\s*(?:id|no|number|#)|nr\.?\s*dosar(?:\s*medical)?|""" +
            """med\.?\s*rec\.?\s*(?:no|#)?|medicininės\s*kortelės\s*nr|номер\s*медицинской\s*карты|""" +
            """\bUR\s*(?:number|no|#)?\b|n[uú]mero\s*de\s*historia|chart\s*(?:no|number|#)?|\bNHS\s*(?:no|""" +
            """number)?\b|numero\s*de\s*historia|historia\s*cl[ií]nica|dossier\s*m[ée]dical|patienten\s*-?\s*id|""" +
            """رقم\s*الملف\s*الطبي|cartella\s*clinica|numero\s*cartella|pati[ëe]ntnummer|health\s*record|""" +
            """patientennummer|dosar\s*medical|pacientennummer|регистрационный|dossiernummer|nr\.?\s*karty|""" +
            """kortelės\s*nr|prontu[áa]rio|aktenzeichen|fallnummer|เวชระเบียน|\bMRN\b|カルテ番号|医疗记录|患者番号|차트번호|환자번호|""" +
            """病历号|病歷號)"""
        ),
        "healthcare.health_plan_id" to py(
            """(?i)(?:health\s*plan\s*(?:id|no|number|#)?(?:\s*is)?|n[ºo]\.?\s*(?:de\s*)?(?:p[óo]liza|seguro)|""" +
            """id\s*plan\s*de\s*s[aă]n[aă]tate|स्वास्थ्य\s*योजना(?:\s*संख्या)?|insurance\s*(?:id|no|number|#)|""" +
            """n[°ºo]\.?\s*(?:de\s*)?mutuelle|n[uú]mero\s*de\s*afiliaci[óo]n|group\s*(?:no|number|#)\s*id|""" +
            """member\s*(?:id|no|number|#)|policy\s*(?:no|number|#|id)|num[ée]ro\s*d['’]?assur[ée]|""" +
            """plan\s*de\s*s[aă]n[aă]tate|szem[eé]lyi\s*biztos[ií]t|subscriber\s*(?:id|no|#)|""" +
            """versicherten\s*-?\s*nr|رقم\s*(?:الت[أا])?مين|\bAOK\b\s*versichert|krankenversicherung|""" +
            """versicherungsnummer|tessera\s*sanitaria|numero\s*assicurato|versichertennummer|zorgverzekering|""" +
            """номер\s*полиса|conv[êe]nio|polisnummer|plan\s*id|convenio|\bCPAM\b|polizza|被保険者番号|保険証番号|보험증번호|医疗保险|""" +
            """건강보험|保险号|医保号|ОМС)"""
        ),
        "financial.bank_account" to py(
            """(?i)(?:bank\s*account\s*(?:no|number|#)?|conta\s*(?:banc[áa]ria|corrente)?|conto\s*(?:corrente|""" +
            """bancario)?|checking\s*(?:account|no|#)?|n[°ºo]\.?\s*(?:de\s*)?compte|\baccount\s*(?:no|number|#)|""" +
            """savings\s*(?:account|no|#)?|n[ºo]\.?\s*(?:de\s*)?cuenta|routing\s*(?:no|number|#)?|""" +
            """\bacct\b\.?\s*(?:no|#)?|\bacc\b\.?\s*(?:no|#)?|n[uú]mero\s*da\s*conta|so\s*t[aà]i\s*kho[aả]n|""" +
            """\ba/?c\b\s*(?:no|#)?|numero\s*de\s*cuenta|num[aă]r\s*de\s*cont|transit\s*(?:no|#)?|konto(?:nummer|""" +
            """nr)?|numero\s*di\s*conto|compte\s*bancaire|cuenta\s*bancaria|t[aà]i\s*kho[aả]n|расчетный\s*счет|""" +
            """sz[aá]mlasz[aá]m|konto\s*-?\s*nr|bankverbindung|rekeningnummer|рахм\s*алхисаб|numer\s*konta|""" +
            """номер\s*счета|cont\s*bancar|banksz[aá]mla|bankrekening|رقم\s*الحساب|sort\s*code|kontonummer|""" +
            """เลขที่บัญชี|nr\s*konta|tilinumero|pankkitili|konto\s*nr|bankkonto|\bABA\b|\bRIB\b|kontonr|银行账号|銀行口座|""" +
            """口座番号|銀行口座|계좌번호|은행계좌|账号|帐号)"""
        ),
        "legal.case_number" to py(
            """(?i)(?:n[ºo]\.?\s*(?:de\s*)?(?:expediente|procedimiento|causa)|n[°ºo]\.?\s*(?:de\s*)?(?:r[ôo]le|""" +
            """dossier|affaire)|num[aă]r\s*(?:dosar|de\s*[ií]nregistrare)|indictment\s*(?:no|number)|""" +
            """docket\s*(?:no|number|#)?|r[ée]f[ée]rence\s*affaire|αριθμ[όο]ς\s*υπ[οό]θεσης|case\s*(?:no|number|#)|""" +
            """cause\s*(?:no|number)|\bb[ií]r[oó]s[aá]gi\b|spr[aá]vne\s*č[ií]slo|č[ií]slo\s*jednac[ií]|""" +
            """file\s*(?:no|number)|sygnatura(?:\s*akt)?|numero\s*di\s*ruolo|gesch[äa]ftsnummer|so\s*v[uụ]\s*[aá]n|""" +
            """so\s*h[oồ]\s*s[oơ]|\bR\.?\s*G\.?\s*n|\bsygn\.?\s*akt\b|procedimento\s*n|m[ åa]lnummer|[üu]gysz[aá]m|""" +
            """aktenzeichen|номер\s*дела|رقم\s*القضية|\bAz\.?\s*:|zaaknummer|asianumero|dosar\s*nr|autos\s*n|""" +
            """rolnummer|дело\s*№|sagsnr|案件编号|事件番号|裁判番号|사건번호|案件号|案号)"""
        ),
        "developer.login_credentials" to py(
            """(?i)(?:identifiants?\s*de\s*connexion|login\s*credentials?|access[_\s]*token|dane\s*logowania|""" +
            """учётные\s*данные|inloggegevens|credentials?|oauth_secret|auth\s*token|anmeldedaten|zugangsdaten|""" +
            """credenciales|oauth_token|credenziali|login\s*=?|бианиевые|ログイン情報|logon|登录凭据|인증정보)"""
        ),
        "credential.password" to py(
            """(?i)(?:mot\s*de\s*passe|كلمة\s*(?:ال)?سر|m[aậ]t\s*kh[aẩ]u|contrase[ñn]a|sl[aā]žvārds|l[öo]senord|""" +
            """adgangskode|passphrase|wachtwoord|jelsz[oó]|parol[aă]|password|passwort|kennwort|has[łl]o|salasana|""" +
            """รหัสผ่าน|\bpwd\b|passwd|pass\b|пароль|senha|heslo|パスワード|비밀번호|密码)"""
        ),
        "online.username" to py(
            """(?i)(?:t[eê]n\s*(?:đăng\s*nh[aậ]p|ng[uư][oờ]i\s*d[uù]ng)|nom\s*d['’]?utilisateur|""" +
            """k[äa]ytt[äa]j[äa]tunnus|felhaszn[aá]l[oó]n[eé]v|nome\s*de\s*usu[áa]rio|nazwa\s*u[żz]ytkownika|""" +
            """nombre\s*de\s*usuario|\bid\s*utilisateur\b|имя\s*пользователя|\bacct\s*name\b|anv[äa]ndarnamn|""" +
            """account\s*name|gebruikersnaam|اسم\s*المستخدم|screen\s*name|nick(?:name)?|nome\s*utente|""" +
            """u[żz]ytkownik|login\s*name|benutzername|пользователь|user\s*name|identifiant|\buserid\b|benutzer\b|""" +
            """vartotojas|brugernavn|ชื่อผู้ใช้|user\s*id|username|\buser\b|usuario|handle|ユーザー名|логин|사용자명|用户名|""" +
            """아이디)"""
        ),
        "developer.device_id" to py(
            """(?i)(?:identifiant\s*(?:de\s*l['’]?)?appareil|device\s*(?:id|asset\s*tag|serial)?|""" +
            """identificador\s*de\s*dispositivo|serial\s*(?:no|number|#)?|num[ée]ro\s*de\s*s[ée]rie|""" +
            """n[uú]mero\s*de\s*serie|device\s*asset\s*tag|ger[äa]te\s*-?\s*id|asset\s*-?\s*nummer|""" +
            """numero\s*di\s*serie|номер\s*устройства|id\s*dispositivo|asset\s*-?\s*nr|ger[äa]tenummer|""" +
            """apparaat\s*id|seriennummer|رقم\s*الجهاز|asset\s*tag|\bSN\b\s*:?|\bIMEI\b|\bUDID\b|\bMEID\b|\bESN\b|""" +
            """デバイス番号|シリアル番号|장치아이디|设备标识|일련번호|设备号|序列号)"""
        ),
    )

    val fieldCues = mapOf(
        "financial.amount" to py(
            """(?i)\b(?:amount|total|salary|balance|fee|price|sum|due|cost|charge|payment|betrag|gehalt|saldo|""" +
            """geb[üu]hr|preis|summe|montant|salaire|solde|frais|prix|importe|salario|saldo|precio|importo|""" +
            """stipendio|prezzo|valor|sal[áa]rio|金额|金額|급여|잔액|사용료|сумма|оклад|баланс|المبلغ|الراتب|kwota|""" +
            """wynagrodzenie|bel[oø]p|bel[ée]ag|summa|sum[ma]|m[ćc]e)\b"""
        ),
        "identity.date_of_birth" to py(
            """(?i)(?:\bDOB\b|\bD\.?O\.?B\.?|date\s*of\s*birth|born(?:\s*on)?|geburtsdatum|geb\.?\s*am|geboren|""" +
            """date\s*de\s*naissance|n[ée]\s*le|fecha\s*de\s*nacimiento|nacid[oa]\s*el|data\s*di\s*nascita|""" +
            """nat[oa]\s*il|data\s*de\s*nascimento|geboortedatum|data\s*urodzenia|生年月日|生日|出生日期|생년월일|""" +
            """дата\s*рождения|تاريخ\s*الميلاد|ng[àa]y\s*sinh|วันเกิด|f[öo]delsedatum|syntym[äa]aika)"""
        ),
        "contact.phone" to py(
            """(?i)\b(?:tel|telephone|t[ée]l[ée]phone|phone|mobile|mob|cell|cellphone|call|fax|whatsapp|handy|""" +
            """telefon|tel[ée]fono|telefono|telefoon|電話|手机|手機|전화|휴대폰|телефон|موبايل|هاتف|telefon|puhelin|tlf|""" +
            """s[đd]t|เบอร์โทร|m[óo]vil|celular|n[úu]mero)\b"""
        ),
        "contact.postal_code" to py(
            """(?i)\b(?:zip|zip\s*code|postal\s*code|postcode|post\s*code|plz|postleitzahl|code\s*postal|""" +
            """c[óo]digo\s*postal|cap|codice\s*postale|c[ée]p|postcode|kod\s*pocztowy|邮编|邮政编码|郵便番号|우편번호|""" +
            """почтовый\s*индекс|الرمز\s*البريدي|postnummer|postinumero|m[ãa]\s*b[uư]u)\b"""
        ),
    )

    val fieldShapes = mapOf(
        "financial.amount" to py(
            """(?:[$€£¥₹₩]\s?\d[\d.,]*(?:\s?[KMB])?|\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|INR|""" +
            """KRW)\s?\d[\d.,]*(?:\s?[KMB])?\b|\b\d[\d.,]*\s?(?:USD|EUR|GBP|JPY|CHF|INR|KRW|dollars|euros|pounds|""" +
            """yen)\b|\b\d[\d.,]*\s?[$€£¥₹₩])"""
        ),
        "identity.date_of_birth" to py(
            """\b(?:\d{1,2}[\/.\-]\d{1,2}[\/.\-]\d{2,4}|\d{4}[\/.\-]\d{1,2}[\/.\-]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|""" +
            """Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\.?\s+(?:Jan|Feb|Mar|Apr|May|Jun|""" +
            """Jul|Aug|Sep|Oct|Nov|Dec|janv|f[ée]vr|mars|avr|mai|juin|juil|ao[ûu]t|sept|oct|nov|d[ée]c|ene|abr|ago|""" +
            """dic|gen|mag|giu|lug|set|ott)[a-zéûô]*\.?\s+\d{4}|""" +
            """\d{1,2}\s*(?:de\s+)?(?:[A-Za-zÀ-ÿ]{3,12})\s*(?:de\s+)?\d{4})\b"""
        ),
        "contact.phone" to py("""(?<!\d{1,2})(?:\+?\d{1,3}[ \-.]?)?(?:\(\d{2,4}\)[ \-.]?)?\d{2,4}[ \-.]?\d{3}[ \-.]?\d{3,4}(?!\d)"""),
        "contact.postal_code" to py("""\b(?:\d{5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}|\d{4}\s?[A-Z]{2}|\d{4})\b"""),
    )

    val bareAmount = py("""(?:[$€£¥₹₩]\s?\d[\d.,]*(?:\s?[KMB])?|\b\d[\d.,]*\s?[$€£¥₹₩])""")
    val passwordValue = py("""["']?(?!@)([^\s"'@][^\s"']{3,59})["']?""")
    val idValue = py("""[A-Za-z0-9@.#][A-Za-z0-9 ./_:@()#\-]{2,40}[A-Za-z0-9)]""")
    val loginPair = py(
        """(?i)\b(?:user|usuario|benutzer|utilisateur|u|login|name)\b\s*[:=]?\s*\S+.{0,8}?\b(?:pass(?:word)?|""" +
        """pwd|passwort|mot\s*de\s*passe|p|token|secret)\b\s*[:=]?\s*\S+"""
    )
    val connectionPassword = py("""(?i)\b[a-z][a-z0-9+.\-]*://[^\s:@/]+:(?!\d+(?:[@\s\"']|$))([^\s:@/]{3,})(?=@|[\s\"']|$)""")
    val version = py("""^v?\d+(?:\.\d+){2,}$""")
    val proseWord = py("""^[A-ZÀ-Þ][a-zà-ÿ]+$""")
    val lowerWord = py("""^[a-zà-öø-ÿ]+$""")
    val separator = py("""[\s:#=.№　：\-"']{0,6}""")

    val passwordWords = setOf(
        "and", "authentication", "cannot", "change", "changed", "expired", "failed", "failure",
        "field", "for", "has", "incorrect", "invalid", "is", "manager", "must", "not", "policy",
        "protected", "recovery", "required", "reset", "rotation", "should", "strength", "the",
        "verification", "was"
    )

    val connectors = setOf(
        "acc", "acc:", "acct", "bsb", "checking", "de", "esn", "fr", "id", "imei", "iva", "nip",
        "no", "no.", "nr", "nr.", "routing", "savings", "sn", "sort", "transit", "tva", "udid",
        "uid", "vat"
    )

    val lettersAllowed = setOf(
        "credential.password", "developer.login_credentials", "online.username"
    )
}
