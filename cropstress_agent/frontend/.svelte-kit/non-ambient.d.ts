
// this file is generated — do not edit it


declare module "svelte/elements" {
	export interface HTMLAttributes<T> {
		'data-sveltekit-keepfocus'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-noscroll'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-preload-code'?:
			| true
			| ''
			| 'eager'
			| 'viewport'
			| 'hover'
			| 'tap'
			| 'off'
			| undefined
			| null;
		'data-sveltekit-preload-data'?: true | '' | 'hover' | 'tap' | 'off' | undefined | null;
		'data-sveltekit-reload'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-replacestate'?: true | '' | 'off' | undefined | null;
	}
}

export {};


declare module "$app/types" {
	type MatcherParam<M> = M extends (param : string) => param is (infer U extends string) ? U : string;

	export interface AppTypes {
		RouteId(): "/" | "/annotations" | "/console" | "/data-sources" | "/expert" | "/history" | "/map" | "/memory" | "/settings" | "/validation" | "/workspace";
		RouteParams(): {
			
		};
		LayoutParams(): {
			"/": Record<string, never>;
			"/annotations": Record<string, never>;
			"/console": Record<string, never>;
			"/data-sources": Record<string, never>;
			"/expert": Record<string, never>;
			"/history": Record<string, never>;
			"/map": Record<string, never>;
			"/memory": Record<string, never>;
			"/settings": Record<string, never>;
			"/validation": Record<string, never>;
			"/workspace": Record<string, never>
		};
		Pathname(): "/" | "/annotations" | "/console" | "/data-sources" | "/expert" | "/history" | "/map" | "/memory" | "/settings" | "/validation" | "/workspace";
		ResolvedPathname(): `${"" | `/${string}`}${ReturnType<AppTypes['Pathname']>}`;
		Asset(): "/fonts/vazirmatn/Vazirmatn-OFL.txt" | "/fonts/vazirmatn/vazirmatn-arabic-400-normal.woff2" | "/fonts/vazirmatn/vazirmatn-arabic-500-normal.woff2" | "/fonts/vazirmatn/vazirmatn-arabic-600-normal.woff2" | "/fonts/vazirmatn/vazirmatn-arabic-700-normal.woff2" | "/fonts/vazirmatn/vazirmatn-latin-400-normal.woff2" | "/fonts/vazirmatn/vazirmatn-latin-500-normal.woff2" | "/fonts/vazirmatn/vazirmatn-latin-600-normal.woff2" | "/fonts/vazirmatn/vazirmatn-latin-700-normal.woff2" | string & {};
	}
}