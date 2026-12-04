export const manifest = (() => {
function __memo(fn) {
	let value;
	return () => value ??= (value = fn());
}

return {
	appDir: "_app",
	appPath: "_app",
	assets: new Set(["fonts/vazirmatn/Vazirmatn-OFL.txt","fonts/vazirmatn/vazirmatn-arabic-400-normal.woff2","fonts/vazirmatn/vazirmatn-arabic-500-normal.woff2","fonts/vazirmatn/vazirmatn-arabic-600-normal.woff2","fonts/vazirmatn/vazirmatn-arabic-700-normal.woff2","fonts/vazirmatn/vazirmatn-latin-400-normal.woff2","fonts/vazirmatn/vazirmatn-latin-500-normal.woff2","fonts/vazirmatn/vazirmatn-latin-600-normal.woff2","fonts/vazirmatn/vazirmatn-latin-700-normal.woff2"]),
	mimeTypes: {".txt":"text/plain",".woff2":"font/woff2"},
	_: {
		client: {start:"_app/immutable/entry/start.cAXNpCAg.js",app:"_app/immutable/entry/app.BPBBPwY2.js",imports:["_app/immutable/entry/start.cAXNpCAg.js","_app/immutable/chunks/sqZ1DlrI.js","_app/immutable/chunks/oOgtBPHZ.js","_app/immutable/chunks/C7ck77bA.js","_app/immutable/entry/app.BPBBPwY2.js","_app/immutable/chunks/C1FmrZbK.js","_app/immutable/chunks/oOgtBPHZ.js","_app/immutable/chunks/wqM_bdn-.js"],stylesheets:[],fonts:[],uses_env_dynamic_public:false},
		nodes: [
			__memo(() => import('./nodes/0.js')),
			__memo(() => import('./nodes/1.js')),
			__memo(() => import('./nodes/2.js')),
			__memo(() => import('./nodes/3.js')),
			__memo(() => import('./nodes/4.js')),
			__memo(() => import('./nodes/5.js')),
			__memo(() => import('./nodes/6.js')),
			__memo(() => import('./nodes/7.js')),
			__memo(() => import('./nodes/8.js')),
			__memo(() => import('./nodes/9.js')),
			__memo(() => import('./nodes/10.js')),
			__memo(() => import('./nodes/11.js')),
			__memo(() => import('./nodes/12.js'))
		],
		remotes: {
			
		},
		routes: [
			{
				id: "/",
				pattern: /^\/$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 2 },
				endpoint: null
			},
			{
				id: "/annotations",
				pattern: /^\/annotations\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 3 },
				endpoint: null
			},
			{
				id: "/console",
				pattern: /^\/console\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 4 },
				endpoint: null
			},
			{
				id: "/data-sources",
				pattern: /^\/data-sources\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 5 },
				endpoint: null
			},
			{
				id: "/expert",
				pattern: /^\/expert\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 6 },
				endpoint: null
			},
			{
				id: "/history",
				pattern: /^\/history\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 7 },
				endpoint: null
			},
			{
				id: "/map",
				pattern: /^\/map\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 8 },
				endpoint: null
			},
			{
				id: "/memory",
				pattern: /^\/memory\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 9 },
				endpoint: null
			},
			{
				id: "/settings",
				pattern: /^\/settings\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 10 },
				endpoint: null
			},
			{
				id: "/validation",
				pattern: /^\/validation\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 11 },
				endpoint: null
			},
			{
				id: "/workspace",
				pattern: /^\/workspace\/?$/,
				params: [],
				page: { layouts: [0,], errors: [1,], leaf: 12 },
				endpoint: null
			}
		],
		prerendered_routes: new Set([]),
		matchers: async () => {
			
			return {  };
		},
		server_assets: {}
	}
}
})();
